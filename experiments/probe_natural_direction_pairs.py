"""Fit a graph-only horizontal response using matched natural mirror pairs."""
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum

import torch

from experiments.calibrate_relational_target import SEED, SOURCE
from experiments.prepare_natural_direction_pairs import DESTINATION, cache_features, make_manifest
from experiments.probe_frozen_native_graph_readout import fit_weights
from experiments.probe_psg_spatial_factors import ALPHAS, errors, features, graph_kernel, residual_gram, weights
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

RIDGE = .1


def signed_features(graph: SceneGraph, reflected: SceneGraph) -> dict:
    direct, mirror = features(graph, True), features(reflected, True)
    return {key: (direct.get(key, 0.)-mirror.get(key, 0.))*.5 for key in direct.keys() | mirror.keys()
            if direct.get(key, 0.) != mirror.get(key, 0.)}



def contextual_order(graph: SceneGraph) -> dict[str, float]:
    """Estimate relative horizontal order from transitive graph reachability."""
    successor, predecessor = defaultdict(set), defaultdict(set)
    for edge in graph.edges:
        if edge.status != 'present' or edge.predicate not in {'to the left of', 'to the right of'}:
            continue
        left,right = (edge.source,edge.target) if edge.predicate=='to the left of' else (edge.target,edge.source)
        successor[left].add(right)
        predecessor[right].add(left)

    def reachable(start, neighbors):
        seen = {start}
        pending = [start]
        while pending:
            unseen = neighbors[pending.pop()] - seen
            seen.update(unseen)
            pending.extend(unseen)
        return len(seen)-1

    result = {}
    for node in graph.nodes:
        a,b = reachable(node.id,predecessor),reachable(node.id,successor)
        if a+b:
            result[node.id] = (a-b)/(a+b)
    return result


def ordinal_features(graph: SceneGraph) -> dict:
    ranks = contextual_order(graph)
    values_by_key = defaultdict(list)
    for node in graph.nodes:
        if node.id not in ranks:
            continue
        rank = ranks[node.id]
        values_by_key[('label_rank',node.label)].append(rank)
        values_by_key[('label_rank_cubic',node.label)].append(rank**3)
        values_by_key[('attributed_rank',node.label,tuple(sorted(node.attributes)))].append(rank)
    scale = max(1.,len(graph.nodes)**.5)
    return {key:fsum(values)/scale for key,values in values_by_key.items()}


def select_ridge(train_vectors, targets, train_pairs):
    kernel = residual_gram(targets)
    folds = torch.tensor([int.from_bytes(sha256(p['family'].encode()).digest()[:4],'big')%4
                          for p in train_pairs])
    partitions = [((folds!=i).nonzero().flatten(),(folds==i).nonzero().flatten()) for i in range(4)]
    losses = {}
    for alpha in ALPHAS:
        losses[alpha] = sum(errors(fit_weights(train_vectors[fit],train_vectors[held],alpha),
                                   kernel,fit,held).sum().item() for fit,held in partitions)
    return min(losses,key=losses.get),losses


def graph_vectors(train_features: list[dict], dev_features: list[dict]) -> tuple[torch.Tensor,torch.Tensor]:
    alphabet = {key:i for i,key in enumerate(sorted({key for row in train_features for key in row}))}
    vectors = torch.zeros((len(train_features)+len(dev_features),len(alphabet)),dtype=torch.float64)
    for i,row in enumerate(train_features+dev_features):
        for key, value in row.items():
            if key in alphabet:
                vectors[i,alphabet[key]] = value
    return vectors[:len(train_features)],vectors[len(train_features):]


@torch.no_grad()
def run(manifest: dict) -> dict:
    contract = NativeFeatureContract()
    statistics = torch.load(SOURCE/'supervised_initialization.pt', weights_only=True,
                            map_location='cpu', mmap=True)['learned']
    mean = statistics['spatial_mean']
    scale = statistics['spatial_variance'].sqrt()
    train, dev = (manifest['splits'][s] for s in ('train','development'))
    bags, train_signed, dev_signed, train_ordinal, dev_ordinal = [], [], [], [], []
    average = torch.empty(len(train),mean.numel())
    difference = torch.empty_like(average)
    for i, pair in enumerate(train+dev):
        direct, mirror = pair['original'], pair['mirrored']
        graph, reflected = (SceneGraph.model_validate(r['graph']) for r in (direct,mirror))
        inventory = features(graph, False)
        if inventory != features(reflected, False):
            raise ValueError('Natural direction intervention changed the computed inventory')
        bags.append(inventory)
        if i < len(train):
            train_signed.append(signed_features(graph,reflected))
            train_ordinal.append(ordinal_features(graph))
            image = (feature_for(direct,SOURCE,contract).values('spatial').float()-mean)/scale
            reflection = (feature_for(mirror,DESTINATION,contract).values('spatial').float()-mean)/scale
            average[i] = ((image+reflection)*.5).flatten()
            difference[i] = ((image-reflection)*.5).flatten()
        else:
            # Score both predictions directly from their supplied graphs.
            dev_signed.extend((signed_features(graph,reflected),signed_features(reflected,graph)))
            dev_ordinal.extend((ordinal_features(graph),ordinal_features(reflected)))
    training = torch.arange(len(train))
    evaluation = torch.arange(len(train),len(train)+len(dev))
    bag_kernel = graph_kernel(bags[:len(train)],bags[len(train):])
    bag = weights(bag_kernel,training,evaluation,RIDGE).float() @ average
    train_vectors, dev_vectors = graph_vectors(train_signed, dev_signed)
    all_predictions = {'fixed_local':fit_weights(train_vectors,dev_vectors,RIDGE).float() @ difference}
    model_choices = {'fixed_local':{'alpha':RIDGE,'cvs':None}}
    for name, (x,y) in {'local_train_cv':(train_vectors,dev_vectors),
                        'ordinal_train_cv':graph_vectors(train_ordinal,dev_ordinal)}.items():
        alpha, cv = select_ridge(x,difference,train)
        all_predictions[name] = fit_weights(x,y,alpha).float() @ difference
        model_choices[name] = {'alpha':alpha,'training_family_cv':cv}
    records = {name:[] for name in all_predictions}
    for i,pair in enumerate(dev):
        views = (('original',SOURCE),('mirrored',DESTINATION))
        target_views = [((feature_for(pair[key],cache,contract).values('spatial').float()-mean)/scale).flatten()
                        for key,cache in views]
        pair_half_difference_mse = ((target_views[0]-target_views[1])*.5).square().mean().item()
        for index, ((key,_),target) in enumerate(zip(views,target_views)):
            for name,directed in all_predictions.items():
                candidates = directed[2*i:2*i+2]
                graph_error = ((bag[i]+candidates[index]-target).square()).mean().item()
                wrong_error = ((bag[i]+candidates[1-index]-target).square()).mean().item()
                bag_error = (bag[i]-target).square().mean().item()
                records[name].append(dict(id=pair[key]['id'],family=pair['family'],
                                    baseline=target.square().mean().item(),graph_error=graph_error,
                                    bag_error=bag_error,gain=bag_error-graph_error,
                                    correct=float(graph_error<wrong_error)+.5*float(graph_error==wrong_error),
                                    total=1,role_margin=wrong_error-graph_error,pair_half_difference_mse=pair_half_difference_mse))
    variants = {}
    for name,rows in records.items():
        denominator = sum(r['baseline'] for r in rows)
        variants[name] = {
            'graph_fve':1-sum(r['graph_error'] for r in rows)/denominator,
            'bag_fve':1-sum(r['bag_error'] for r in rows)/denominator,
            'graph_minus_bag':family_interval(rows,'gain','baseline',SEED,10000),
            'direction_accuracy':family_interval(rows,'correct','total',SEED,10000),
            'direction_margin':family_interval(rows,'role_margin','baseline',SEED,10000),
            'observed_pair_opportunity':family_interval(rows,'pair_half_difference_mse','baseline',SEED,10000),
            **model_choices[name], 'records':rows,
        }
    result = {
        'training_families':len(train), 'development_families':len(dev), 'variants':variants,
        'opportunity_scope':'Observed DEV half difference within each pair. It includes all pixel-reflection '
                            'effects and is only a descriptive upper bound for adding a signed residual.',
        'scope':'Natural horizontal reflection with partial source-positive lateral facts only. '
                'The learned inventory decoder predicts the pair-average representation. The directed residual is '
                'fit from half differences and changes sign on a flipped graph. Both predictions use graph only. '
                'Ordinal features count each node’s transitive predecessors and successors without pixel positions. '
                'Each target is the unchanged native Qwen activation of its own actual image.',
    }
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__ == '__main__':
    torch.set_num_threads(8)
    manifest = make_manifest()
    cache_features(manifest)
    result = run(manifest)
    print(json.dumps({name:{k:v for k,v in runs.items() if k!='records'}
                      for name,runs in result['variants'].items()},indent=2))

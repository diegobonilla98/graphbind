"""Fit graph-only ridge readouts on PSG spatial activations and qualitative order."""
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
import math

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_natural_relational_readiness import DESTINATION
from experiments.run_psg_readiness_residual import prepare_training_view
from experiments.train_relational_residual import reviewed_reassignment
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

ALPHAS = (.1, .3, 1., 3., 10.)


def features(graph: SceneGraph, full: bool) -> dict:
    graph = graph.symbols_only()
    labels = {n.id:(n.label,tuple(sorted(n.attributes))) for n in graph.nodes}
    objects = Counter(labels.values())
    blocks = {'node': objects}
    if full:
        outward = defaultdict(list)
        for edge in graph.edges:
            outward[edge.source].append((edge.predicate,labels[edge.target]))
        blocks |= {
            'predicate': Counter(edge.predicate for edge in graph.edges),
            'directed': Counter((labels[edge.source],edge.predicate,labels[edge.target]) for edge in graph.edges),
            'same_source': Counter((labels[source],a,b) for source,edges in outward.items()
                                   for a,b in combinations(sorted(edges),2)),
        }
    result = {('count','nodes'): math.log1p(len(graph.nodes))/4}
    for block, counts in blocks.items():
        denominator = math.sqrt(sum(count**2 for count in counts.values())) or 1
        result.update({(block,key): count/denominator for key,count in counts.items()})
    return result


def graph_kernel(train, evaluate):
    keys = {key for row in train for key in row}
    alphabet = {key:i for i,key in enumerate(sorted(keys))}
    vectors = torch.zeros((len(train)+len(evaluate),len(alphabet)))
    for i,row in enumerate([*train,*evaluate]):
        for key,value in row.items():
            if key in alphabet:
                vectors[i,alphabet[key]] = value
    return (vectors @ vectors.T).double()


def weights(graph, train, queries, alpha):
    square = graph[train][:,train]
    col, overall = square.mean(0),square.mean()
    center = square-col-col[:,None]+overall
    cross = graph[queries][:,train]
    cross = cross-col-cross.mean(1,keepdim=True)+overall
    penalty = alpha*center.diag().mean().clamp_min(1e-9)
    deviations = torch.linalg.solve(center+penalty*torch.eye(len(train)),cross.T).T
    return deviations + (1.-deviations.sum(1,keepdim=True))/len(train)


def errors(weights, target, train, query):
    gram = target[train][:,train]
    cross = target[query][:,train]
    err = ((weights@gram)*weights).sum(1)-2*(cross*weights).sum(1)+target.diag()[query]
    return err.clamp_min(0.)


def residual_gram(target_residuals: torch.Tensor) -> torch.Tensor:
    """Accumulate native wide-vector dot products before normalization in float64."""
    count, dimensions = target_residuals.shape
    gram = torch.zeros((count,count), dtype=torch.float64, device=target_residuals.device)
    for chunk in target_residuals.split(16384,dim=1):
        wide = chunk.double()
        gram.addmm_(wide,wide.T)
    return gram/dimensions


def target_kernel(train_rows, dev_rows):
    contract = NativeFeatureContract()
    stats = torch.load(SOURCE/'supervised_initialization.pt', weights_only=True, map_location='cpu', mmap=True)['learned']
    center = stats['spatial_mean']
    scale = stats['spatial_variance'].sqrt()
    rows = [*train_rows,*dev_rows]
    normalized = torch.empty((len(rows), center.numel()))
    for i,row in enumerate(rows):
        values = feature_for(row,SOURCE,contract).levels.float()
        normalized[i] = ((values-center)/scale).flatten()
    return residual_gram(normalized)


def evaluate(train_rows, dev_rows, target, full, reviews):
    train_graphs = [SceneGraph.model_validate(r['graph']) for r in train_rows]
    dev_graphs = [SceneGraph.model_validate(r['graph']) for r in dev_rows]
    reviewed = [(i,reviewed_reassignment(graph,reviews[r['id']])) for i,(r,graph) in enumerate(zip(dev_rows,dev_graphs))
                if r['id'] in reviews]
    x = [features(g,full) for g in train_graphs]
    evaluate = [features(g,full) for g in dev_graphs]+[features(g,full) for _,g in reviewed]
    graph = graph_kernel(x,evaluate)
    folds = torch.tensor([int.from_bytes(hashlib.sha256(r['source_group'].encode()).digest()[:4],'big')%4 for r in train_rows])
    splits = [((folds!=i).nonzero().flatten(),(folds==i).nonzero().flatten()) for i in range(4)]
    objective = {
        alpha: sum(errors(weights(graph,fit,held,alpha),target,fit,held).sum().item() for fit,held in splits)
        for alpha in ALPHAS
    }
    chosen = min(objective,key=objective.get)
    train = torch.arange(len(train_rows))
    dev = torch.arange(len(train_rows),len(train_rows)+len(dev_rows))
    predict = weights(graph,train,dev,chosen)
    prediction_error = errors(predict,target,train,dev)
    role_results = []
    if reviewed:
        wrong_indices = torch.arange(len(train_rows)+len(dev_rows),len(graph))
        targets = dev[[i for i,_ in reviewed]]
        swapped = errors(weights(graph,train,wrong_indices,chosen),target,train,targets)
        for (i,_),wrong in zip(reviewed,swapped):
            role_results.append(dict(id=dev_rows[i]['id'],error=prediction_error[i].item(),reassigned_error=wrong.item(),
                                     correct_lower_error=bool(prediction_error[i]<wrong)))
    return dict(errors=prediction_error.tolist(), alpha=chosen, train_family_cv_total=objective, role_swaps=role_results)


def run():
    raw = json.loads((DESTINATION/'manifest.json').read_text())
    spatial = json.loads((DESTINATION/'qualitative_order_sparse_view.json').read_text())
    quality = json.loads((OUTPUT/'psg_role_quality.json').read_text())
    reviews = json.loads((DESTINATION/'role_review.json').read_text())['accepted']
    flag = quality['cohorts']['pilot_training']['flagged_edges']
    train, dev = prepare_training_view(raw['train'],flag),raw['development']
    return compare(train, dev, reviews, augmented=(prepare_training_view(spatial['train'],flag),spatial['development']))


def compare(train, dev, reviews, augmented=None):
    target = target_kernel(train,dev)
    normalizer = target.diag()[len(train):].tolist()
    views = {
        'bag': evaluate(train,dev,target,False,reviews),
        'raw_graph': evaluate(train,dev,target,True,reviews),
    }
    if augmented is not None:
        add_train, add_dev = augmented
        if [r['id'] for r in add_train] != [r['id'] for r in train] or [r['id'] for r in add_dev] != [r['id'] for r in dev]:
            raise ValueError('Order ablation must use the identical set of target records in the same order')
        views['sparse_order_graph'] = evaluate(add_train,add_dev,target,True,reviews)
    for result in views.values():
        result['fve'] = 1-sum(result['errors'])/sum(normalizer)
        pairs = [dict(family=r['source_group'],baseline=den,gain=bag-full)
                 for r,den,bag,full in zip(dev,normalizer,views['bag']['errors'],result['errors'])]
        result['vs_bag'] = family_interval(pairs,'gain','baseline',SEED,10000)
    return dict(views=views, train_count=len(train), development_count=len(dev),
                development_ids=[r['id'] for r in dev],
                scope=f'Fixed {train[0]["provenance"]["dataset"]} source cohort. Ridge penalty selected with TRAIN-family folds. Exact native target '
                      'MSE from the activation Gram matrix. Directed triples and shared-subject pairs are explicit local '
                      'descriptors. They do not preserve arbitrary global graph topology.')


if __name__ == '__main__':
    torch.set_num_threads(10)
    result = run()
    atomic_json(OUTPUT/'psg_spatial_factor_probe.json',result)
    print(json.dumps({k:{n:v for n,v in m.items() if n!='errors'} for k,m in result['views'].items()},indent=2))

"""Small spatial decoder probe with explicit local relation and shared-endpoint descriptors."""
from collections import Counter, defaultdict
import json

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED
from experiments.prepare_relational_compositions import DESTINATION, make_manifest
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

RIDGE = 0.5


def descriptors(graph: SceneGraph, include_edges: bool) -> Counter:
    labels = {n.id: n.label for n in graph.nodes}
    full = {n.id: (n.label,tuple(sorted(n.attributes))) for n in graph.nodes}
    counts = Counter(('node', attrs) for attrs in full.values())
    if not include_edges:
        return counts
    outward = defaultdict(list)
    for edge in graph.edges:
        if edge.status == 'present':
            outward[edge.source].append((edge.predicate,edge.target))
    for source, relations in outward.items():
        for predicate, target in relations:
            counts['edge', full[source], predicate, full[target]] += 1
            counts['edge_labels', labels[source], predicate, labels[target]] += 1
        for direction, reference in relations:
            if direction not in {'left of','right of'}:
                continue
            for role, item in relations:
                if role in {'holding','wearing'}:
                    counts['position_and_role', labels[source], direction, labels[reference], role, labels[item]] += 1
                    counts['position_and_role_color', full[source], direction, labels[reference], role, labels[item]] += 1
    return counts


def experiment():
    data = make_manifest()['splits']
    contract = NativeFeatureContract()
    shape = (len(contract.levels),contract.tokens,contract.channels)
    summaries = {}
    inventory_sum, inventory_count = {}, Counter()
    full_sum, full_count = {}, Counter()
    total = torch.zeros(shape)
    squares = torch.zeros(len(contract.levels),1,1)
    for row in data['train']:
        graph = SceneGraph.model_validate(row['graph'])
        bag, code = canonical_graph_json(graph,False),canonical_graph_json(graph)
        target = feature_for(row,DESTINATION,contract).levels.float()
        summaries[code] = (bag,graph)
        if code not in full_sum:
            full_sum[code] = torch.zeros(shape)
        if bag not in inventory_sum:
            inventory_sum[bag] = torch.zeros(shape)
        inventory_sum[bag] += target
        full_sum[code] += target
        inventory_count[bag] += 1
        full_count[code] += 1
        total += target
        squares += target.square().mean((1,2),keepdim=True)
    mean = total / len(data['train'])
    variance = (squares / len(data['train']) - mean.square().mean((1,2),keepdim=True)).clamp_min(1e-6)
    inventories = {bag: value/inventory_count[bag] for bag,value in inventory_sum.items()}
    residuals = torch.stack([(full_sum[code]/full_count[code]-inventories[bag]).flatten()
                             for code,(bag,_) in summaries.items()])
    predict = {}
    for scope in ('graph','bag'):
        encoded = [descriptors(graph,scope=='graph') for _,graph in summaries.values()]
        vocab = sorted({key for counts in encoded for key in counts})
        vector = lambda counts: torch.tensor([counts[key] for key in vocab],dtype=torch.float32)
        x = torch.stack([vector(v) for v in encoded])
        gram = x@x.T
        dual = torch.linalg.solve(gram + RIDGE*torch.eye(len(gram)), residuals)
        predictions = {}
        for split in ('seen_codes','unseen_codes'):
            for row in data[split]:
                graph = SceneGraph.model_validate(row['graph'])
                key = canonical_graph_json(graph, include_edges=scope=='graph')
                if key not in predictions:
                    coef = vector(descriptors(graph,scope=='graph')) @ x.T
                    predictions[key] = inventories[canonical_graph_json(graph,False)] + (coef@dual).reshape(shape)
        predict[scope] = predictions
    result = {}
    error = lambda prediction,target: ((prediction-target).square()/variance).mean().item()
    for split in ('seen_codes','unseen_codes'):
        pairs = defaultdict(list)
        for row in data[split]:
            pairs[row['source_group']].append(row)
        rows = []
        for family, pair in pairs.items():
            graphs = [SceneGraph.model_validate(row['graph']) for row in pair]
            codes = [canonical_graph_json(g) for g in graphs]
            bag = canonical_graph_json(graphs[0],False)
            assert bag == canonical_graph_json(graphs[1],False)
            for i,row in enumerate(pair):
                target = feature_for(row,DESTINATION,contract).levels.float()
                graph_error = error(predict['graph'][codes[i]],target)
                bag_error = error(predict['bag'][bag],target)
                swap = error(predict['graph'][codes[1-i]],target)
                rows.append(dict(id=row['id'],family=family,graph_error=graph_error,bag_error=bag_error,
                                 baseline=error(mean,target), gain=bag_error-graph_error,
                                 correct=float(graph_error<swap)+.5*float(graph_error==swap), total=1))
        result[split] = dict(
            graph_minus_bag=family_interval(rows,'gain','baseline',SEED,10000),
            role_accuracy=family_interval(rows,'correct','total',SEED,10000), records=rows)
    return dict(development=result, ridge=RIDGE, fit_codes=len(summaries),
                scope='Controlled decoder only. Uses graph-derived local facts and selected shared-subject joins. '
                      'This limited descriptor deliberately cannot represent arbitrary global topology.')


if __name__ == '__main__':
    torch.set_num_threads(6)
    result = experiment()
    atomic_json(OUTPUT/'compositional_graph_factor_probe.json',result)
    print(json.dumps({k:{n:v for n,v in r.items() if n!='records'} for k,r in result['development'].items()},indent=2))

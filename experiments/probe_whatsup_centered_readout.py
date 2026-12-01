"""Separate the frozen tabletop readout's inventory mean and arrangement residual."""
from collections import Counter
import json
from pathlib import Path

import torch

from experiments.calibrate_relational_target import SEED
from experiments.probe_whatsup_joint import SOURCE, photo_graph
from experiments.probe_whatsup_spatial import ALPHA, RELATIONS, reciprocal_graph, symbols
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_evaluation import family_interval
from graphbind.schema import SceneGraph

OUT = SOURCE/'inventory_search_readout'
OPTIONS = RELATIONS['clevr']


def bag(graph: SceneGraph) -> Counter:
    return Counter({('object',label):count for label,count in Counter(n.label for n in graph.nodes).items()})


def contrast(graph: SceneGraph) -> dict:
    first,second = sorted(n.label for n in graph.nodes)
    encoded = symbols(graph,'bound_edge')
    average = Counter()
    for direction in OPTIONS:
        average.update(symbols(reciprocal_graph(first,second,direction),'bound_edge'))
    keys = encoded.keys() | average.keys()
    return {key: encoded.get(key,0.) - average.get(key,0.)/len(OPTIONS) for key in keys}


class Ridge:
    """Store graph-to-TRAIN weights, so full reconstruction MSE can use feature Gram products."""
    def __init__(self, rows: list[dict], with_intercept: bool):
        self.keys = sorted({key for row in rows for key,value in row.items() if value})
        self.with_intercept = with_intercept
        training = self.matrix(rows)
        self.mean = training.mean(0) if with_intercept else torch.zeros_like(training[0])
        features = training - self.mean
        ridge = features @ features.T
        ridge += ALPHA * ridge.diag().mean().clamp_min(1e-9) * torch.eye(len(rows), dtype=torch.float64)
        self.projection = torch.linalg.solve(ridge,features).T

    def matrix(self, rows: list[dict]) -> torch.Tensor:
        return torch.tensor([[row.get(key,0.) for key in self.keys] for row in rows], dtype=torch.float64)

    def coefficients(self, rows: list[dict]) -> torch.Tensor:
        result = (self.matrix(rows) - self.mean) @ self.projection
        if self.with_intercept:
            result += (1.-result.sum(1,keepdim=True))/result.shape[1]
        return result


def read_gram(cache: torch.Tensor, indices: list[int]) -> torch.Tensor:
    features = cache.flatten(1)
    gram = torch.zeros((len(indices),len(indices)), dtype=torch.float64)
    rows = torch.tensor(indices)
    for pos in range(0,features.shape[1],16384):
        tile = features[:,pos:pos+16384][rows].double()
        gram.addmm_(tile,tile.T)
    return gram/features.shape[1]


def prepare_fit(rows):
    train = [photo_graph(row) for row in rows]
    families = [r['family'] for r in rows]
    if set(Counter(families).values()) != {4}:
        raise ValueError('Centered arrangement training requires complete registered quartets')
    original = Ridge([symbols(graph,'bound_edge') for graph in train], True)
    inventory = Ridge([bag(g) for g in train], True)
    residual = Ridge([contrast(g) for g in train], False)
    # Each column of the projection subtracts that example's TRAIN family mean.
    same_family = torch.tensor([[a==b for b in families] for a in families], dtype=torch.float64)
    train_projection = torch.eye(len(train),dtype=torch.float64) - same_family/4.
    return original,inventory,residual,train_projection


def candidate_losses(graphs, readers, gram, fit_count, target_index):
    original,inventory,residual,train_projection = readers
    full = original.coefficients([symbols(g,'bound_edge') for g in graphs])
    mean_fit = inventory.coefficients([bag(g) for g in graphs])
    centered = mean_fit + residual.coefficients([contrast(g) for g in graphs]) @ train_projection
    gfit = gram[:fit_count,:fit_count]
    ref = gram[:fit_count,target_index]
    actual = gram[target_index,target_index]
    variance = gfit.diag().mean() - gfit.mean()
    raw = {'original':full,'inventory':mean_fit,'centered':centered}
    losses = {k: ((w*(w@gfit)).sum(1)-2*w@ref+actual).div(variance).tolist() for k,w in raw.items()}
    baseline = float((gfit.mean()-2*ref.mean()+actual)/variance)
    return losses,baseline


def score_panel(rows, sources, readers, gram, name_to_index, count):
    records = []
    for row,source in zip(rows,sources,strict=True):
        if source['name'] != row['name']:
            raise ValueError('Candidate and pixel ordering disagree')
        codes = list(source['candidates'])
        truth = source['truth']
        # Keep one row per real photo, including when the candidate set excludes the gold graph.
        if not codes:
            raise ValueError('The scored controlled graph space cannot be empty')
        graphs = [SceneGraph.model_validate_json(g) for g in codes]
        losses,base = candidate_losses(graphs,readers,gram,count,name_to_index[row['name']])
        original = min(range(len(codes)),key=lambda i:losses['original'][i])
        improved = min(range(len(codes)),key=lambda i:losses['centered'][i])
        records.append({'name':row['name'],'family':row['family'],'truth':truth,'baseline':base,
                        'truth_in_candidates':truth in codes,'candidate_codes':codes,'losses':losses,
                        'original':codes[original],'centered':codes[improved],
                        'original_gain':base-losses['original'][original],
                        'centered_gain':base-losses['centered'][improved],
                        'delta':losses['original'][original]-losses['centered'][improved],
                        'exact_delta':int(codes[improved]==truth)-int(codes[original]==truth),'n':1})
    total = {k:{'exact':sum(r[k]==r['truth'] for r in records),
                'fve':family_interval(records,k+'_gain','baseline',SEED,3000)} for k in ('original','centered')}
    return records,total|{'truth_in_candidates':sum(r['truth_in_candidates'] for r in records),
                          'fve_delta':family_interval(records,'delta','baseline',SEED,3000),
                          'exact_delta':family_interval(records,'exact_delta','n',SEED,3000)}


def earlier_inputs():
    a,b = (SOURCE/name for name in ('edge_exploration','edge_exploration_replication'))
    first,second = (json.loads((p/'protocol.json').read_text()) for p in (a,b))
    if first['fit'] != second['fit']:
        raise ValueError('Prior pilots used distinct decoder fits')
    groups = {name:(protocol[key],json.loads((root/f'{key}_predictions.json').read_text()))
              for name,protocol,root,key in [('first_seed',first,a,'fresh_held'),
                ('second_seed',second,b,'fresh_held'),('known_challenge',first,a,'known_challenge')]}
    return first['fit'],groups


def new_inputs():
    path = SOURCE/'inventory_search'
    if json.loads((path/'state.json').read_text())['stage'] != 'complete':
        raise ValueError('The paired inventory run must complete before its readout is compared')
    protocol = json.loads((path/'protocol.json').read_text())
    groups = {}
    for panel,rows in protocol['panels'].items():
        predictions = json.loads((path/f'{panel}_predictions.json').read_text())
        for r in predictions:
            r['candidates'] = [g for g,d in r['candidates'].items() if d['inventory'] in r['menu_beam']]
        groups[panel] = rows,predictions
    return protocol['decoder_fit'],groups


def run(*, from_inventory_search=False):
    torch.set_num_threads(6)
    fit,panels = new_inputs() if from_inventory_search else earlier_inputs()
    folder = OUT/('expanded_inventory' if from_inventory_search else 'fixed_inventory')
    folder.mkdir(parents=True,exist_ok=False)
    cache_path = SOURCE/'qwen_native.pt'
    expected = json.loads((SOURCE/'qwen_native_extraction.json').read_text())['sha256']
    if image_sha256(cache_path) != expected:
        raise ValueError('Native frozen target cache differs from registration')
    cached = torch.load(cache_path,weights_only=True,map_location='cpu',mmap=True)
    held = [r for rows,_ in panels.values() for r in rows]
    if {r['family'] for r in fit} & {r['family'] for r in held}:
        raise ValueError('Held and fit families overlap')
    for row in fit+held:
        if cached['sha256'][row['cache_index']] != row['sha256']:
            raise ValueError('The full tensor does not match a scored photo')
    atomic_json(folder/'protocol.json',{'source_sha256':image_sha256(Path(__file__)),'cache_sha256':expected,
        'fit':fit,'panel_files':{p:[r['name'] for r in rows] for p,(rows,_) in panels.items()},
        'alpha':ALPHA,'scope':'Same four native feature levels and exact same TRAIN mean and variance. '
        'Two graph-only components independently fit the inventory mean and arrangement residual. '
        'Fit residuals subtract each TRAIN family mean; query features subtract the mean over the four '
        'hypothetical graph arrangements for the candidate inventory. No held pixels or family means '
        'enter the reconstructed tensor. Compare lowest reconstruction error over identical saved graph proposals.'})
    gram = read_gram(cached['targets'],[r['cache_index'] for r in fit+held])
    readers = prepare_fit(fit)
    by_name = {r['name']:i+len(fit) for i,r in enumerate(held)}
    results = {}
    for panel,(rows,source) in panels.items():
        losses,result = score_panel(rows,source,readers,gram,by_name,len(fit))
        atomic_json(folder/f'{panel}_readout.json',losses)
        results[panel] = result
    atomic_json(folder/'result.json',results)
    return results


if __name__ == '__main__':
    run()

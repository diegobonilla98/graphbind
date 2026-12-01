"""Fit a small convex residual readout over frozen whole-graph Qwen states."""
from collections import defaultdict
import json
import time

import torch
from torch.nn import functional as F

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_relational_compositions import DESTINATION as CACHE, make_manifest
from experiments.train_relational_residual import ARM, SETTINGS, fit_bag_means, load_examples, load_model
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_training import memory_guard

DESTINATION = OUTPUT/'frozen_whole_graph_readout'
RIDGE = 0.1


def fit_weights(train_vectors: torch.Tensor, test_vectors: torch.Tensor,
                alpha: float = RIDGE) -> torch.Tensor:
    """Dual solution with the penalty scaled to mean TRAIN kernel variance."""
    if train_vectors.ndim != 2 or test_vectors.shape[1:] != train_vectors.shape[1:]:
        raise ValueError('Frozen graph descriptors must share a fixed feature shape')
    kernel = train_vectors @ train_vectors.T
    scale = kernel.diag().mean().clamp_min(1e-9)
    regularized = kernel + alpha*scale*torch.eye(len(kernel), dtype=kernel.dtype, device=kernel.device)
    return torch.linalg.solve(regularized, (train_vectors @ test_vectors.T)).T


@torch.no_grad()
def whole_graph_vectors(model, examples, scope: str) -> dict[str, torch.Tensor]:
    vectors = {}
    for example in examples:
        code = canonical_graph_json(example.graph, include_edges=scope=='graph')
        if code not in vectors:
            values, mask, count = model._graph_inputs(example.graph, ARM, scope)
            hidden = model.base.model.language_model(inputs_embeds=values, attention_mask=mask,
                past_key_values=None, use_cache=False, return_dict=True).last_hidden_state[0,-count:]
            normalized = model.readouts[f'{ARM}_bag'].norm(hidden.float()).flatten()
            vectors[code] = F.normalize(normalized, dim=0).cpu()
    return vectors


def fit_residuals(vectors, bag_by_code, train_codes, targets):
    train_by_bag = defaultdict(list)
    for code in train_codes:
        train_by_bag[bag_by_code[code]].append(vectors[code])
    center = {bag: torch.stack(group).mean(0) for bag,group in train_by_bag.items()}
    codes = list(vectors)
    centered = {code: vectors[code]-center[bag_by_code[code]] for code in codes}
    a = torch.stack([centered[code] for code in train_codes]).double()
    b = torch.stack([centered[code] for code in codes]).double()
    weights = fit_weights(a, b).float()
    predictions = weights @ targets
    return dict(zip(codes, predictions))


@torch.no_grad()
def run() -> dict:
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    DESTINATION.mkdir(parents=True)
    settings = json.loads(SETTINGS.read_text())
    memory_guard(dict(settings, output_dir=str(DESTINATION)))
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    started = time.monotonic()
    splits = make_manifest()['splits']
    train = load_examples(splits['train'])
    dev = {name:load_examples(splits[name]) for name in ('seen_codes','unseen_codes')}
    all_examples = train + [e for group in dev.values() for e in group]
    atomic_json(DESTINATION/'protocol.json', {
        'train_records': [e.row['id'] for e in train], 'dev_records': {k:[e.row['id'] for e in v] for k,v in dev.items()},
        'ridge': RIDGE, 'frozen_adapter': 'spatial_bag', 'checkpoint': str(SOURCE/'supervised_initialization.pt'),
        'scope': 'Frozen whole-graph language states and equal-capacity inventory control. '
                 'Both use TRAIN-only bag means. Fixed penalty. Reconstruct the identical spatial feature tensor.',
    })
    model = load_model(settings, SOURCE/'supervised_initialization.pt').eval()
    model.readouts['spatial_graph'].queries.copy_(model.readouts['spatial_bag'].queries)
    bases = {bag:value.cpu() for bag,value in fit_bag_means(model, train, CACHE).items()}
    sums, code_members = {}, defaultdict(int)
    for e in train:
        code = canonical_graph_json(e.graph)
        target = feature_for(e.row,CACHE,model.contract).values(ARM).float()
        if code not in sums:
            sums[code] = torch.zeros_like(target)
        sums[code] += target-bases[e.bag]
        code_members[code] += 1
    train_codes = list(sums)
    if len(set(code_members.values())) != 1:
        raise ValueError('Equal graph-code counts are required for this readout comparison')
    targets = torch.stack([(sums[code]/code_members[code]).flatten() for code in train_codes])
    predictions = {}
    for scope in ('graph','bag'):
        with model.adapter('spatial_bag'):
            vectors = whole_graph_vectors(model, all_examples, scope)
        by_code = {canonical_graph_json(e.graph):e.bag for e in all_examples}
        # Associate each full code with the selected input representation. Several
        # codes get the exact same vector in the independently fitted bag control.
        if scope=='bag':
            vectors = {code:vectors[bag] for code,bag in by_code.items()}
        residuals = fit_residuals(vectors,by_code,train_codes,targets)
        predictions[scope] = {code:bases[by_code[code]]+residual.reshape(model.spatial_mean.shape)
                              for code,residual in residuals.items()}
    center, variance = model.spatial_mean.cpu(), model.spatial_variance.cpu()
    development = {}
    for name,group in dev.items():
        by_family = defaultdict(list)
        for e in group:
            by_family[e.row['source_group']].append(e)
        records = []
        for family, (first,second) in by_family.items():
            if first.bag != second.bag:
                raise ValueError('Expected graph pairs with the same inventory')
            for example,other in ((first,second),(second,first)):
                h = feature_for(example.row,CACHE,model.contract).values(ARM).float()
                code, wrong_code = canonical_graph_json(example.graph),canonical_graph_json(other.graph)
                error = lambda p: ((p-h).square()/variance).mean().item()
                graph, bag = (error(predictions[scope][code]) for scope in ('graph','bag'))
                wrong = error(predictions['graph'][wrong_code])
                records.append(dict(
                    id=example.row['id'],family=family,graph_error=graph,bag_error=bag,
                    frozen_bag_error=error(bases[example.bag]),baseline=error(center),gain=bag-graph,
                    correct=float(graph<wrong)+.5*float(graph==wrong),total=1,role_margin=wrong-graph,
                ))
        baseline = sum(r['baseline'] for r in records)
        measures = {scope+'_fve':1-sum(r[scope+'_error'] for r in records)/baseline
                    for scope in ('graph','bag','frozen_bag')}
        measures['graph_minus_bag'] = family_interval(records,'gain','baseline',SEED,10000)
        measures['role_accuracy'] = family_interval(records,'correct','total',SEED,10000)
        measures['role_margin'] = family_interval(records,'role_margin','baseline',SEED,10000)
        measures['passed'] = (measures['graph_minus_bag']['ci95'][0]>0
                              and measures['graph_fve']>measures['frozen_bag_fve']
                              and measures['role_accuracy']['ci95'][0]>.5)
        development[name] = measures | {'records': records}
    result = dict(status='completed',development=development,seconds=time.monotonic()-started,
                  training_codes=len(train_codes),training_images=len(train),ridge=RIDGE)
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__ == '__main__':
    run()

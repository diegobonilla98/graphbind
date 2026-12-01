"""Matched graph-only spatial residuals with a frozen attributed-inventory baseline."""
from collections import defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_adapters import copy_adapter
from graphbind.relational_autoencoder import GraphFeatureReadout, RelationalFeatureAutoencoder, load_reset_checkpoint
from graphbind.relational_data import reset_vocabulary
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.relational_optimization import make_optimizer
from graphbind.relational_training import memory_guard
from graphbind.schema import SceneGraph

SETTINGS = SOURCE.parents[1] / 'configs/relational_reset.json'
CHECKPOINT = SOURCE.parent / 'controlled_relational_decoder_20261106_v31/completed_matched_epoch.pt'
ARM = 'spatial'


@dataclass
class Example:
    row: dict
    graph: SceneGraph
    bag: str


def load_examples(rows: list[dict]) -> list[Example]:
    examples = []
    for row in rows:
        graph = SceneGraph.model_validate(row['graph'])
        examples.append(Example(row, graph, canonical_graph_json(graph, include_edges=False)))
    return examples


def load_model(settings: dict, checkpoint: Path) -> RelationalFeatureAutoencoder:
    controller = LatentGraphLM(settings['model_id'], settings['revision'],
                              local_model_path=settings['local_model_path'], max_pixels=384**2)
    model = RelationalFeatureAutoencoder(controller, reset_vocabulary(settings), NativeFeatureContract(),
                                        settings['adapter_rank'], settings['context_limit'])
    load_reset_checkpoint(checkpoint, model, restore_rng=False)
    return model


def initialize_residuals(model: RelationalFeatureAutoencoder) -> None:
    # Retain the pretrained semantic adapter prior and give both branches the same fresh readout.
    copy_adapter(model.base, 'spatial_bag', 'spatial_graph')
    head = GraphFeatureReadout(model.base.config.text_config.hidden_size, model.contract, ARM)
    for scope in ('graph', 'bag'):
        model.readouts[f'{ARM}_{scope}'].load_state_dict(head.state_dict())


def relative_prediction(model: RelationalFeatureAutoencoder, graph: SceneGraph, scope: str) -> torch.Tensor:
    center = model.spatial_mean - model.spatial_mean.mean(1, keepdim=True)
    return model.reconstruct(graph, ARM, scope) - center


def reviewed_reassignment(graph: SceneGraph, review: dict) -> SceneGraph:
    index = next(i for i,e in enumerate(graph.edges)
                 if (e.source,e.target,e.predicate) == (review['source'],review['target'],review['predicate']))
    edges = list(graph.edges)
    edges[index] = edges[index].model_copy(update={'source': review['wrong_source']})
    changed = SceneGraph.model_validate({'nodes': graph.nodes, 'edges': edges})
    if canonical_graph_json(changed) == canonical_graph_json(graph):
        raise ValueError('A reviewed role intervention is isomorphic to the source graph')
    if canonical_graph_json(changed, False) != canonical_graph_json(graph, False):
        raise ValueError('A reviewed role intervention changed the inventory')
    return changed


@torch.no_grad()
def evaluate(model, examples, targets, bases, reviewed_swaps=None) -> dict:
    model.eval()
    grouped = defaultdict(list)
    for i, example in enumerate(examples):
        grouped[example.row['source_group']].append(i)
    predictions, by_graph, by_bag = {}, {}, {}
    for i, e in enumerate(examples):
        wire = canonical_graph_json(e.graph)
        if wire not in by_graph:
            by_graph[wire] = bases[e.bag] + relative_prediction(model, e.graph, 'graph')
        if e.bag not in by_bag:
            by_bag[e.bag] = bases[e.bag] + relative_prediction(model, e.graph, 'bag')
        predictions[i] = by_graph[wire], by_bag[e.bag]
    error = lambda p, t: model.normalized_mse(p, t, ARM).item()
    records = []
    for family, indices in grouped.items():
        for i in indices:
            target = targets[i]
            example = examples[i]
            full, bag = predictions[i]
            graph_error, bag_error = error(full, target), error(bag, target)
            rec = dict(id=example.row['id'], family=family, kind=example.row.get('kind', 'natural'),
                       graph_error=graph_error, bag_error=bag_error, gain=bag_error-graph_error,
                       frozen_bag_error=error(bases[example.bag], target),
                       baseline=error(model.spatial_mean, target))
            if len(indices) == 2 and examples[indices[0]].bag == examples[indices[1]].bag:
                other = next(j for j in indices if j != i)
                if canonical_graph_json(example.graph) == canonical_graph_json(examples[other].graph):
                    raise ValueError('Counterfactual does not change the graph')
                swapped, swapped_bag = predictions[other]
                if not torch.equal(bag, swapped_bag):
                    raise ValueError('Same inventory must yield the same bag prediction')
                rec['swap_gain'] = error(swapped, target) - graph_error
                rec['correct'] = float(rec['swap_gain'] > 0) + .5*float(rec['swap_gain'] == 0)
                rec['total'] = 1
            records.append(rec)
    reviewed = []
    for i, example in enumerate(examples):
        if not reviewed_swaps or example.row['id'] not in reviewed_swaps:
            continue
        review = reviewed_swaps[example.row['id']]
        changed = reviewed_reassignment(example.graph, review)
        original = error(predictions[i][0], targets[i])
        wrong = error(bases[example.bag] + relative_prediction(model, changed, 'graph'), targets[i])
        reviewed.append(dict(id=example.row['id'], original_error=original, wrong_endpoint_error=wrong,
                             correct_lower_error=original<wrong, intervention=review))
    all_baseline = sum(r['baseline'] for r in records)
    pair = [r for r in records if 'total' in r]
    graph = examples[0].graph
    canonical = canonical_graph_json(graph)
    renames = {n.id: f'renamed_{i}' for i,n in enumerate(graph.nodes)}
    equivalent = SceneGraph.model_validate({
        'nodes': [n.model_dump() | {'id': renames[n.id]} for n in reversed(graph.nodes)],
        'edges': [e.model_dump() | {'source': renames[e.source], 'target': renames[e.target]} for e in reversed(graph.edges)],
    })
    restored = SceneGraph.model_validate_json(graph.model_dump_json())
    for version in (equivalent, restored):
        if canonical_graph_json(version) != canonical or not torch.equal(relative_prediction(model, version, 'graph'),
                                                                         relative_prediction(model, graph, 'graph')):
            raise ValueError('Residual decoder changed under JSON roundtrip or consistent ID/permutation')
    return {
        **{name+'_fve': 1-sum(r[name+'_error'] for r in records)/all_baseline for name in ('graph','bag','frozen_bag')},
        'graph_minus_bag': family_interval(records, 'gain', 'baseline', SEED, 10000),
        'role_accuracy': family_interval(pair, 'correct', 'total', SEED, 10000),
        'role_margin': family_interval(pair, 'swap_gain', 'baseline', SEED, 10000),
        'by_kind': {
            kind: {
                'graph_minus_bag': family_interval(group, 'gain', 'baseline', SEED, 10000),
                'role_accuracy': family_interval([r for r in group if 'total' in r], 'correct', 'total', SEED, 10000),
            }
            for kind in sorted({r['kind'] for r in records})
            if (group := [r for r in records if r['kind'] == kind])
        },
        'json_permutation_id_invariance': True,
        'reviewed_single_image_role_reassignments': reviewed,
        'records': records,
    }


@torch.no_grad()
def fit_bag_means(model, train, cache):
    shape = model.spatial_mean.shape
    sums = defaultdict(lambda: torch.zeros(shape, dtype=torch.float64))
    counts = defaultdict(int)
    total = torch.zeros(shape, dtype=torch.float64)
    squares = torch.zeros_like(model.spatial_variance, device='cpu', dtype=torch.float64)
    for example in train:
        native = feature_for(example.row, cache, model.contract).values(ARM).double()
        sums[example.bag] += native
        counts[example.bag] += 1
        total += native
        squares += native.square().mean((1, 2), keepdim=True)
    mean = total / len(train)
    var = (squares / len(train) - mean.square().mean((1, 2), keepdim=True)).clamp_min(1e-6)
    device = model.controller.device
    model.set_statistics(ARM, mean.float().to(device), var.float().to(device))
    return {bag: (value/counts[bag]).float().to(device) for bag, value in sums.items()}


def run(train_rows, dev_sets, cache, destination, checkpoint=CHECKPOINT, epochs=2, max_seconds=1200,
        baseline='checkpoint_bag', reviewed_swaps=None):
    if baseline not in {'checkpoint_bag', 'train_bag_means'}:
        raise ValueError(f'Unknown frozen bag baseline: {baseline}')
    destination.mkdir(parents=True, exist_ok=False)
    settings = json.loads(SETTINGS.read_text())
    started = time.monotonic()
    guard = dict(settings, output_dir=str(destination))
    atomic_json(destination / 'protocol.json', {
        'epochs': epochs, 'seed': SEED, 'checkpoint': str(checkpoint), 'target': 'unmodified native Qwen spatial',
        'max_seconds': max_seconds, 'baseline': baseline, 'reviewed_swaps': reviewed_swaps, 'train_records': [row['id'] for row in train_rows],
        'development_records': {name: [row['id'] for row in rows] for name,rows in dev_sets.items()},
        'gate': 'Each required development suite must have graph-minus-bag CI lower > 0. For exact paired renders, '
                'also require role accuracy CI lower > 0.5. Require graph FVE > frozen-bag FVE.',
    })
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    try:
        memory_guard(guard)
        train = load_examples(train_rows)
        development = {name: load_examples(rows) for name, rows in dev_sets.items()}
        for examples in development.values():
            for key in (lambda e: e.row['source_group'], lambda e: e.row['provenance']['image_sha256']):
                if {key(e) for e in train} & {key(e) for e in examples}:
                    raise ValueError('TRAIN and DEV overlap')
        model = load_model(settings, checkpoint)
        bases = {}
        all_examples = train + [e for group in development.values() for e in group]
        if baseline == 'train_bag_means':
            bases = fit_bag_means(model, train, cache)
            if set(bases) != {e.bag for e in all_examples}:
                raise ValueError('This experiment requires all evaluation inventories to occur in TRAIN')
        else:
            with torch.no_grad():
                for e in all_examples:
                    if e.bag not in bases:
                        bases[e.bag] = model.reconstruct(e.graph, ARM, 'bag').detach()
        initialize_residuals(model)
        dev_targets = {
            name: [feature_for(e.row, cache, model.contract).values(ARM).to(model.controller.device) for e in group]
            for name, group in development.items()
        }
        initial = {name: evaluate(model, group, dev_targets[name], bases, reviewed_swaps) for name,group in development.items()}
        atomic_json(destination / 'initial.json', initial)
        model.enable_checkpointing()
        for scope in ('graph', 'bag'):
            optimizer = make_optimizer(model, ARM, scope, settings['learning_rate'], settings['head_learning_rate'])
            model.base.model.language_model.train()
            for epoch in range(epochs):
                order = list(range(len(train)))
                random.Random(SEED + epoch).shuffle(order)
                running_loss = 0.
                for step, index in enumerate(order, start=1):
                    if time.monotonic() - started >= max_seconds:
                        raise TimeoutError('Matched residual experiment exhausted its dedicated wall time')
                    e = train[index]
                    target = feature_for(e.row, cache, model.contract).values(ARM).to(model.controller.device).clone()
                    optimizer.zero_grad(set_to_none=True)
                    with model.adapter(f'{ARM}_{scope}'):
                        reconstructed = bases[e.bag] + relative_prediction(model, e.graph, scope)
                        loss = model.normalized_mse(reconstructed, target, ARM)
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters_for(ARM, scope), 1., error_if_nonfinite=True)
                    optimizer.step()
                    running_loss += loss.detach().item()
                    if step == len(order) or step % 32 == 1:
                        memory_guard(guard)
                        atomic_json(destination/'state.json', dict(
                            stage='training', scope=scope, epoch=epoch+1, step=step, total=len(order),
                            train_loss=running_loss/step, seconds=time.monotonic()-started))
                epoch_path = destination / f'{scope}_epoch{epoch+1}.pt'
                temporary = epoch_path.with_suffix('.tmp')
                learned = {key: value for key, value in model.learned_state().items()
                           if f'spatial_{scope}' in key}
                torch.save(dict(learned=learned, optimizer=optimizer.state_dict(),
                                epoch=epoch+1, scope=scope, cpu_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state_all()), temporary)
                temporary.replace(epoch_path)
        result = {name: evaluate(model, group, dev_targets[name], bases, reviewed_swaps) for name,group in development.items()}
        gates = {}
        for name, metrics in result.items():
            gain = metrics['graph_minus_bag']['ci95'][0]
            accuracy = metrics['role_accuracy']['ci95']
            gates[name] = gain > 0 and metrics['graph_fve'] > metrics['frozen_bag_fve'] and (accuracy is None or accuracy[0] > .5)
        learned = {key: value for key, value in model.learned_state().items()
                   if ('spatial_graph' in key or 'spatial_bag' in key or key.startswith('spatial_'))}
        torch.save(dict(learned=learned, frozen_baseline=baseline, initial_checkpoint=str(checkpoint),
                        train_bag_means={code: value.cpu() for code,value in bases.items()}
                        if baseline == 'train_bag_means' else {}, feature_contract=model.contract.fingerprint()),
                   destination/'residual.pt')
        atomic_json(destination/'result.json', dict(status='completed', passed=gates,
                    updates_per_arm=len(train)*epochs, seconds=time.monotonic()-started, development=result))
        atomic_json(destination/'state.json', dict(stage='completed', passed=gates))
    except BaseException as error:
        atomic_json(destination/'failure.json', dict(error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    cohort = json.loads((SOURCE/'controlled/manifest.json').read_text())['splits']
    run(cohort['train'], {'seen_codes_new_renders': cohort['dev']}, SOURCE, OUTPUT/'controlled_native_residual_r1')

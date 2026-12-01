from dataclasses import asdict
from pathlib import Path
import gc
import hashlib
import json
import os
import random
import shutil
import time
import torch
import torch.nn.functional as F
from graphbind.checkpoint import restore_rng
from graphbind.config import ModelConfig
from graphbind.discrete import GraphBatch
from graphbind.feature_reconstruction import GraphFeatureDecoder, reconstruction_target
from graphbind.features import FeatureDataset
from graphbind.image_data import atomic_json, image_sha256
from graphbind.pretraining_pilot import PilotNotifications, ram_snapshot
from graphbind.readout_initialization import initialize_ridge_readout
from graphbind.schema import SceneGraph, Vocabulary
from graphbind.symbolic_audit import SPATIAL_PREDICATES

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/graph_feature_probe.json'


def prepare(settings: dict):
    if settings.get('label_initialization') != 'frozen_siglip_text':
        raise ValueError('This probe requires the explicit frozen_siglip_text label-lookup initialization')
    source = Path(settings['source_run'])
    train, val = FeatureDataset(source / 'train.jsonl', 'tokens'), FeatureDataset(source / 'val.jsonl', 'tokens')
    if train.identity != val.identity or {e.source_group for e in train.examples} & {e.source_group for e in val.examples}:
        raise ValueError('Oracle decoder probe requires matching feature identities and disjoint source families')
    if any(len({e.source_group for e in data.examples}) < 2 for data in [train, val]):
        raise ValueError('Wrong-graph controls require at least two image families in each split')
    vocabulary = Vocabulary.load(settings['vocabulary'])
    semantics = torch.load(settings['semantic_vectors'], weights_only=True, map_location='cpu')
    if semantics['vocabulary_checksum'] != vocabulary.fingerprint() or semantics['revision'] != train.identity['revision']:
        raise ValueError('Constant label semantics must match the training vocabulary and frozen feature revision')
    return train, val, vocabulary, semantics


def make_decoder(settings, vocabulary, semantics, mean, scale):
    torch.manual_seed(settings['seed'])
    model = GraphFeatureDecoder(ModelConfig(**settings['model']), vocabulary, mean, scale)
    generator = torch.Generator().manual_seed(settings['seed'])
    projection, _ = torch.linalg.qr(torch.randn(semantics['objects'].shape[-1], model.config.dim, generator=generator))
    for name, parameter in [('objects', model.encoder.object_embedding), ('attributes', model.encoder.attribute_embedding),
            ('predicates', model.encoder.relation_embedding)]:
        with torch.no_grad():
            parameter.copy_(F.normalize(semantics[name].float() @ projection, dim=-1))
        parameter.requires_grad_(False)
    return model.to(settings['device'])


def encoder_training(model, enabled):
    for name, parameter in model.encoder.named_parameters():
        parameter.requires_grad_(enabled and name not in {'object_embedding', 'attribute_embedding', 'relation_embedding'})


def make_optimizer(model, settings):
    encoder = [p for name, p in model.encoder.named_parameters() if name not in {'object_embedding', 'attribute_embedding', 'relation_embedding'}]
    return torch.optim.AdamW([{'params': encoder, 'lr': settings.get('encoder_learning_rate', settings['learning_rate'])},
        {'params': list(model.reconstructor.parameters()), 'lr': settings['learning_rate']}], weight_decay=.01, fused=True)


@torch.inference_mode()
def initialize_decoder_readout(model, rows, targets, view, settings):
    if settings.get('readout_initialization', 'zero') == 'zero':
        return {'method': 'zero'}
    if settings['readout_initialization'] != 'training_family_ridge':
        raise ValueError('Readout initialization must be zero or training_family_ridge')
    model.eval()
    features = []
    with torch.autocast(settings['device'], dtype=torch.bfloat16, enabled=settings['amp']):
        for row in rows:
            graph = encode_graph(graph_view(row['example'].graph, view), model.vocabulary, model.config.max_nodes, settings['device'])
            features.append(model.encoder(graph)[0].float().cpu())
    normalized_targets = ((targets - model.target_mean) / model.target_scale).cpu()
    weight, bias, report = initialize_ridge_readout(torch.stack(features), normalized_targets,
        [r['example'].source_group for r in rows])
    model.reconstructor.weight.copy_(weight.to(settings['device']))
    model.reconstructor.bias.copy_(bias.to(settings['device']))
    return {'method': settings['readout_initialization'], **report}


def graph_view(graph: SceneGraph, view: str, intervention: str = 'correct') -> SceneGraph:
    result = graph.symbols_only()
    if view == 'nodes':
        return result.model_copy(update={'edges': []})
    if view != 'full':
        raise ValueError('Graph input view must be full or nodes')
    if intervention == 'remove_spatial':
        return result.model_copy(update={'edges': [e for e in result.edges if e.predicate not in SPATIAL_PREDICATES]})
    if intervention == 'reverse_spatial':
        return result.model_copy(update={'edges': [e.model_copy(update={'source': e.target, 'target': e.source})
            if e.predicate in SPATIAL_PREDICATES else e for e in result.edges]})
    if intervention != 'correct':
        raise ValueError('Unknown graph intervention')
    return result


def encode_graph(graph, vocabulary, capacity, device):
    if len(graph.nodes) > capacity:
        raise ValueError('Source graph exceeds configured capacity; refusing graph truncation')
    return GraphBatch.from_graphs([graph], vocabulary, max(1, len(graph.nodes))).to(device)


def step(model, graph, target, settings, optimizer=None):
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    batch = encode_graph(graph, model.vocabulary, model.config.max_nodes, settings['device'])
    with torch.autocast(settings['device'], dtype=torch.bfloat16, enabled=settings['amp']):
        prediction = model(batch)[0]
        loss = (prediction - target).square().mean() / model.target_scale.square()
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite graph feature reconstruction loss')
    if optimizer is not None:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return loss, prediction


@torch.inference_mode()
def evaluate(model, rows, targets, settings, view, controls=False):
    model.eval()
    sums = {k: 0. for k in ['correct', 'wrong_graph', 'reverse_spatial', 'remove_spatial']}
    denominator = float((targets - model.target_mean).square().sum())
    if denominator <= 1e-10:
        raise ValueError('Probe targets have no variation relative to the training mean')
    for i, row in enumerate(rows):
        variants = ['correct', 'wrong_graph', 'reverse_spatial', 'remove_spatial'] if controls else ['correct']
        for variant in variants:
            other = (i + 7) % len(rows)
            while rows[other]['example'].source_group == row['example'].source_group:
                other = (other + 1) % len(rows)
            source = rows[other] if variant == 'wrong_graph' else row
            graph = graph_view(source['example'].graph, view, variant if variant in {'reverse_spatial', 'remove_spatial'} else 'correct')
            _, prediction = step(model, graph, targets[i], settings)
            sums[variant] += float((prediction - targets[i]).square().sum())
    return {k: {'fve': 1 - value / denominator, 'mse': value / targets.numel()}
        for k, value in sums.items() if controls or k == 'correct'}


def save(path, model, optimizer, settings, signature, epoch, best, target_kind='spatial', graph_input='full'):
    payload = {'format': 'graph_feature_decoder_v2', 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'settings': settings, 'signature': signature, 'epoch': epoch, 'best_validation_fve': best,
        'vocabulary': model.vocabulary.as_dict(), 'vocabulary_checksum': model.vocabulary.fingerprint(),
        'feature_identity': settings['frozen_feature_identity'],
        'target_contract': {'kind': target_kind, 'grid_size': settings['grid_size'] if target_kind == 'spatial' else 1,
            'channels': settings['feature_channels'], 'normalization': 'l2_per_feature_vector', 'graph_input': graph_input},
        'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(), 'cuda_rng': torch.cuda.get_rng_state_all()}
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def benchmark(settings, train, vocabulary, semantics):
    output = Path(settings['output_dir']) / 'preflight'
    output.mkdir(parents=True, exist_ok=True)
    rows = [train[i] for i in range(len(train))]
    targets = torch.stack([reconstruction_target(r['tokens'], r['target'], 'spatial', settings['grid_size']) for r in rows]).to(settings['device'])
    mean = targets.mean(0)
    scale = (targets - mean).square().mean().sqrt()
    model = make_decoder(settings, vocabulary, semantics, mean, scale)
    initialization = initialize_decoder_readout(model, rows, targets, 'full', settings)
    atomic_json(output / 'readout_initialization.json', initialization)
    optimizer = make_optimizer(model, settings)
    largest = max(range(len(rows)), key=lambda i: len(rows[i]['example'].graph.nodes))
    graph = graph_view(rows[largest]['example'].graph, 'full')
    step(model, graph, targets[largest], settings, optimizer)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    began = time.monotonic()
    step(model, graph, targets[largest], settings, optimizer)
    torch.cuda.synchronize()
    seconds = time.monotonic() - began
    save(output / 'resume.pt', model, optimizer, settings, 'preflight', 1, 0.)
    step(model, graph, targets[largest], settings, optimizer)
    expected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    payload = torch.load(output / 'resume.pt', weights_only=True, map_location='cpu')
    restored = make_decoder(settings, vocabulary, semantics, mean, scale)
    restored.load_state_dict(payload['model'])
    resumed_optimizer = make_optimizer(restored, settings)
    resumed_optimizer.load_state_dict(payload['optimizer'])
    restore_rng(payload)
    step(restored, graph, targets[largest], settings, resumed_optimizer)
    difference = max(float((expected[k] - v.detach().cpu()).abs().max()) for k, v in restored.state_dict().items())
    if difference != 0:
        raise ValueError(f'Graph feature decoder exact continuation failed: {difference}')
    report = {'nodes': len(graph.nodes), 'edges': len(graph.edges), 'truncated_nodes': 0, 'truncated_edges': 0,
        'optimizer_step_seconds': seconds, 'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'exact_resume_max_parameter_difference': difference, **ram_snapshot()}
    atomic_json(output / 'result.json', report)
    print(json.dumps(report), flush=True)


def run_probe():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(4)
    settings = json.loads(CONFIG.read_text())
    train, val, vocabulary, semantics = prepare(settings)
    settings['frozen_feature_identity'] = train.identity
    settings['feature_channels'] = train[0]['tokens'].shape[-1]
    if settings.get('benchmark_only'):
        benchmark(settings, train, vocabulary, semantics)
        return
    output = Path(settings['output_dir'])
    output.mkdir(exist_ok=True)
    for package in ['graphbind', 'experiments']:
        shutil.copytree(ROOT / package, output / 'source' / package, ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
    rows = {split: [data[i] for i in range(len(data))] for split, data in [('train', train), ('val', val)]}
    notifications = PilotNotifications(output, settings['telegram'])
    notifications.send(f"GraphBind supplied-graph reconstruction probe: {len(train)} train/{len(val)} val records; ordinary MSE, pooled versus {settings['grid_size']}x{settings['grid_size']} spatial targets, full versus node-only graph inputs. Frozen constant training-vocabulary text lookups. Parser unchanged; no joint real-image training or corpus scaling.")
    results = {}
    try:
        for kind in ['pooled', 'spatial']:
            targets = {split: torch.stack([reconstruction_target(r['tokens'], r['target'], kind, settings['grid_size']) for r in values]).to(settings['device']) for split, values in rows.items()}
            mean = targets['train'].mean(0)
            scale = (targets['train'] - mean).square().mean().sqrt()
            for view in ['full', 'nodes']:
                name = f'{kind}_{view}'
                directory = output / name
                directory.mkdir(exist_ok=True)
                if (directory / 'last.pt').exists() and not settings['resume']:
                    raise FileExistsError('Probe checkpoint exists; resume explicitly or select a new output directory')
                signature_payload = {'settings': {k: v for k, v in settings.items() if k not in {'resume', 'benchmark_only'}},
                    'target': kind, 'graph_view': view, 'vocabulary': vocabulary.fingerprint(),
                    'train_manifest': image_sha256(Path(settings['source_run']) / 'train.jsonl'),
                    'val_manifest': image_sha256(Path(settings['source_run']) / 'val.jsonl'),
                    'semantics': image_sha256(settings['semantic_vectors']),
                    'code': {p: image_sha256(ROOT / p) for p in ['experiments/train_graph_feature_probe.py',
                        'graphbind/feature_reconstruction.py', 'graphbind/readout_initialization.py',
                        'graphbind/graph_encoder.py', 'graphbind/discrete.py']}}
                signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
                model = make_decoder(settings, vocabulary, semantics, mean, scale)
                if not (directory / 'last.pt').exists():
                    initialization = initialize_decoder_readout(model, rows['train'], targets['train'], view, settings)
                    atomic_json(directory / 'readout_initialization.json', initialization)
                optimizer = make_optimizer(model, settings)
                start, best = 0, -float('inf')
                if (directory / 'last.pt').exists():
                    if not settings['resume']:
                        raise FileExistsError('Probe checkpoint exists; resume explicitly or select a new output directory')
                    payload = torch.load(directory / 'last.pt', weights_only=True, map_location='cpu')
                    if payload['signature'] != signature:
                        raise ValueError('Probe checkpoint data, target, architecture or code identity differs')
                    model.load_state_dict(payload['model'])
                    optimizer.load_state_dict(payload['optimizer'])
                    restore_rng(payload)
                    start, best = payload['epoch'], payload['best_validation_fve']
                atomic_json(directory / 'identity.json', signature_payload)
                durations, last_notice = [], time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                for epoch in range(start, settings['epochs']):
                    encoder_training(model, epoch >= settings.get('freeze_encoder_epochs', 0))
                    model.train()
                    order = list(range(len(train)))
                    random.Random(settings['seed'] + epoch).shuffle(order)
                    losses = []
                    for i in order:
                        began = time.monotonic()
                        loss, _ = step(model, graph_view(rows['train'][i]['example'].graph, view), targets['train'][i], settings, optimizer)
                        losses.append(float(loss.detach()))
                        durations.append(time.monotonic() - began)
                        if len(durations) % 24 == 0:
                            memory = ram_snapshot()
                            if memory['available_ram_gib'] < 20 or memory['swap_used_gib'] > .1:
                                raise RuntimeError('Probe reached memory/swap guard; stopped without graph truncation')
                            eta = ((settings['epochs'] - epoch) * len(train) - len(losses)) * sum(durations[-32:]) / min(32, len(durations))
                            atomic_json(output / 'state.json', {'stage': 'training', 'arm': name, 'epoch': epoch + 1,
                                'step': epoch * len(train) + len(losses), 'steps_this_arm': settings['epochs'] * len(train),
                                'eta_optimizer_seconds_this_arm': eta, 'normalized_mse': losses[-1],
                                'updated_at': time.time(), 'automatic_scaling': False, **memory})
                        if time.monotonic() - last_notice > 60:
                            eta = ((settings['epochs'] - epoch) * len(train) - len(losses)) * sum(durations[-32:]) / min(32, len(durations))
                            notifications.send(f'GraphBind oracle-input probe {name}: epoch {epoch + 1}/{settings["epochs"]}, MSE/variance {losses[-1]:.3f}; remaining optimizer ETA ~{eta / 60:.1f} min for this arm, excluding evaluation and other arms.')
                            last_notice = time.monotonic()
                    metrics = evaluate(model, rows['val'], targets['val'], settings, view)
                    score = metrics['correct']['fve']
                    improved = score > best
                    best = max(best, score)
                    save(directory / 'last.pt', model, optimizer, settings, signature, epoch + 1, best, kind, view)
                    if improved:
                        save(directory / 'best.pt', model, optimizer, settings, signature, epoch + 1, best, kind, view)
                    record = {'epoch': epoch + 1, 'training_normalized_mse': sum(losses) / len(losses), 'validation': metrics,
                        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30}
                    with (directory / 'metrics.jsonl').open('a') as stream:
                        stream.write(json.dumps(record) + '\n')
                    print(json.dumps({'arm': name, **record}), flush=True)
                final = {split: evaluate(model, values, targets[split], settings, view, controls=True) for split, values in rows.items()}
                graph = graph_view(rows['val'][0]['example'].graph, view)
                batch = encode_graph(graph, vocabulary, model.config.max_nodes, settings['device'])
                restored = encode_graph(SceneGraph.model_validate_json(graph.model_dump_json()), vocabulary, model.config.max_nodes, settings['device'])
                precision = torch.get_float32_matmul_precision()
                torch.set_float32_matmul_precision('highest')
                with torch.inference_mode():
                    a, b = model(batch), model(restored)
                    c = model(batch.permute(torch.arange(batch.objects.shape[1] - 1, -1, -1, device=settings['device'])))
                torch.set_float32_matmul_precision(precision)
                final['json_roundtrip_max_abs'] = float((a - b).abs().max())
                final['permutation_max_abs'] = float((a - c).abs().max())
                atomic_json(directory / 'result.json', final)
                results[name] = final
                notifications.send(f'GraphBind {name} supplied-graph probe finished. Held-out FVE {final["val"]["correct"]["fve"]:.3f}; wrong-graph FVE {final["val"]["wrong_graph"]["fve"]:.3f}; reversed-spatial FVE {final["val"]["reverse_spatial"]["fve"]:.3f}. This is decoder research with supplied partial graphs, not image-to-graph success.')
                del model, optimizer
                gc.collect()
                torch.cuda.empty_cache()
        atomic_json(output / 'result.json', {'results': results, 'scope': 'Supplied partial graphs to frozen features. Parser unchanged. Input ablations are not negative labels; no target graphs or nodes are truncated. Best and last checkpoints retained; final controls use last checkpoint.'})
        atomic_json(output / 'state.json', {'stage': 'completed', 'automatic_scaling': False})
    except BaseException as error:
        atomic_json(output / 'state.json', {'stage': 'failed', 'error_type': type(error).__name__})
        notifications.send(f'GraphBind reconstruction probe stopped: {type(error).__name__}; checkpoints retained.')
        raise
    finally:
        notifications.close()


if __name__ == '__main__':
    run_probe()

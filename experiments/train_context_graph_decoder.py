from collections import Counter
from pathlib import Path
import hashlib
import json
import time
import torch
import torch.nn.functional as F
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import GraphContextFeatures, GraphContextReadout, LatentGraphLM
from graphbind.pretraining_pilot import PilotNotifications, ram_snapshot
from graphbind.schema import SceneGraph

CONFIG = Path(__file__).resolve().parents[1] / 'configs/latent_graph_lm_pilot.json'


def source_rows(settings: dict) -> dict[str, list[dict]]:
    selection = json.loads((Path(settings['source_run']) / 'selection.json').read_text())['splits']
    rows = {}
    families = set()
    for split, records in selection.items():
        rows[split] = []
        for record in records:
            example = record['example']
            family = example['source_group']
            if family in families:
                raise ValueError('Family is repeated across this representative cohort')
            families.add(family)
            cached = torch.load(record['feature_path'], weights_only=True, map_location='cpu')
            if cached['image_sha256'] != record['image_sha256'] or cached['cache_signature'] != record['cache_signature']:
                raise ValueError('Frozen image target provenance differs from approved source record')
            rows[split].append({'id': example['id'], 'family': family, 'source': example['provenance']['dataset'],
                'graph': SceneGraph.model_validate(example['graph']), 'target': F.normalize(cached['pooled'].float(), dim=0)})
    return rows


def predict(readout: GraphContextReadout, features: torch.Tensor) -> torch.Tensor:
    return readout.readout((features - readout.mean) / readout.scale)


def fit_with_family_cv(features: torch.Tensor, targets: torch.Tensor, rows: list[dict], settings: dict):
    folds = torch.tensor([int(hashlib.sha256(f"{settings['seed']}:{r['family']}".encode()).hexdigest()[:8], 16)
        % settings['decoder_cv_folds'] for r in rows], device=features.device)
    scores = []
    for ridge in settings['decoder_ridge_candidates']:
        error = 0.
        for fold in range(settings['decoder_cv_folds']):
            held = folds == fold
            model = GraphContextReadout(features.shape[1], targets.shape[1]).to(features.device)
            model.fit_ridge(features[~held], targets[~held], ridge)
            error += float((predict(model, features[held]) - targets[held]).square().sum())
        scores.append({'ridge': ridge, 'family_cv_mse': error / targets.numel()})
    best = min(scores, key=lambda s: s['family_cv_mse'])['ridge']
    model = GraphContextReadout(features.shape[1], targets.shape[1]).to(features.device)
    model.fit_ridge(features, targets, best)
    return model, scores, best


def feature_matrix(rows: list[dict], encoder: GraphContextFeatures, mode: str, output: Path,
                   notifier: PilotNotifications, split: str) -> torch.Tensor:
    vectors, started, last_notification = [], time.monotonic(), 0.
    for offset in range(0, len(rows), 16):
        block = rows[offset:offset + 16]
        encoder.cache([r['graph'] for r in block], mode)
        vectors.extend(encoder(r['graph'], mode) for r in block)
        done = len(vectors)
        elapsed = time.monotonic() - started
        state = {'stage': 'graph_only_frozen_features', 'mode': mode, 'split': split,
            'completed': done, 'records': len(rows), 'eta_seconds': (len(rows) - done) * elapsed / done,
            'seconds_per_graph': elapsed / done, 'cached_texts': len(encoder.values), **ram_snapshot()}
        atomic_json(output / 'decoder_state.json', state)
        if time.monotonic() - last_notification > 60 or done == len(rows):
            print(json.dumps(state), flush=True)
            notifier.send(f"GraphBind graph-only pretrained decoder features: {mode}/{split}, {done}/{len(rows)}, ETA {state['eta_seconds']/60:.1f} min. All supplied graph nodes/edges retained; this is frozen graph-text encoding, before the affine MSE fit.")
            last_notification = time.monotonic()
        if done % 128 == 0:
            encoder.save()
    encoder.save()
    return torch.stack(vectors).cuda()


@torch.no_grad()
def run(settings: dict) -> dict:
    if settings['automatic_scaling']:
        raise ValueError('Only the explicitly bounded cohort is authorized')
    torch.set_num_threads(settings['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    output = Path(settings['output_dir'])
    rows = source_rows(settings)
    mean = torch.stack([r['target'] for r in rows['train']]).mean(0).cuda()
    train = [r for r in rows['train'] if r['source'] in settings['decoder_sources'] and r['graph'].nodes]
    validation = [r for r in rows['val'] if r['graph'].nodes]
    model = LatentGraphLM(settings['model_id'], settings['revision'], max_pixels=settings['max_pixels'],
        local_model_path=settings.get('local_model_path'))
    encoder = GraphContextFeatures(model, output / 'graph_context_features.pt')
    notifier = PilotNotifications(output, settings['telegram'])
    target = torch.stack([r['target'] for r in train]).cuda()
    report = {'modes': {}, 'train_records': len(train), 'val_records': len(validation),
        'excluded_empty_scopes': sum(not r['graph'].nodes for r in rows['train']),
        'scope': 'Supervised graph-to-fixed-SigLIP2 embedding decoder initialization on approved original partial source annotations. Three train-family CV folds select ridge; no validation fitting or paid annotations. PACO is excluded from whole-image decoder training but retained as a validation diagnostic. This is not joint parser training.'}
    try:
        for mode in settings['decoder_feature_modes']:
            x = feature_matrix(train, encoder, mode, output, notifier, 'train')
            readout, scores, ridge = fit_with_family_cv(x, target, train, settings)
            checkpoint = {'format': 'pretrained_latent_graph_autoencoder_v1', 'decoder_state': readout.state_dict(),
                'decoder_mode': mode, 'feature_dim': x.shape[1], 'target_dim': target.shape[1],
                'target_contract': {'kind': 'pooled', 'normalization': 'l2', 'channels': 1152,
                    'revision': 'dd658faac399427308559e2c3ac1e99cbe43845d'},
                'target_train_mean': mean.cpu(), 'target_train_variance': torch.stack([r['target'] for r in rows['train']]).var(0, unbiased=False).mean(),
                'pretrained_model_id': model.model_id, 'resolved_revision': model.revision,
                'vocabulary_checksum': model.vocabulary_checksum, 'parser_adapters': {},
                'source_selection_sha256': image_sha256(Path(settings['source_run']) / 'selection.json'),
                'settings': settings, 'selected_ridge': ridge, 'family_cv': scores,
                'phase': 'supervised_decoder_initialization', 'joint_optimizer_steps': 0}
            torch.save(checkpoint, output / f'decoder_{mode}.pt')
            vx = feature_matrix(validation, encoder, mode, output, notifier, 'val')
            predictions = predict(readout, vx)
            metrics = {}
            for source in ['gqa', 'paco', 'psg']:
                selected = [i for i, r in enumerate(validation) if r['source'] == source]
                y = torch.stack([validation[i]['target'] for i in selected]).cuda()
                denom = (y - mean).square().sum()
                wrong = selected[7:] + selected[:7]
                metrics[source] = {'records': len(selected),
                    'supplied_graph_fve': 1 - float((predictions[selected] - y).square().sum() / denom),
                    'wrong_graph_fve': 1 - float((predictions[wrong] - y).square().sum() / denom),
                    'outside_decoder_training_sources': source not in settings['decoder_sources']}
            actual = []
            path = output / 'pretrained_refined_predictions.json'
            if path.exists():
                val_by_id = {r['id']: r for r in validation}
                for record in json.loads(path.read_text())['records']:
                    graph = SceneGraph.model_validate(record['prediction'])
                    embedding = readout(graph, encoder, mode)
                    y = val_by_id[record['id']]['target'].cuda()
                    reverse = graph.model_copy(update={'edges': [e.model_copy(update={
                        'source': e.target, 'target': e.source}) for e in graph.edges]})
                    reversed_embedding = readout(reverse, encoder, mode)
                    actual.append({'id': record['id'], 'mse': float((embedding - y).square().mean()),
                        'training_mean_baseline_mse': float((mean - y).square().mean()),
                        'reversed_edges_mse': float((reversed_embedding - y).square().mean()),
                        'nodes': len(graph.nodes), 'edges': len(graph.edges)})
            report['modes'][mode] = {'selected_ridge': ridge, 'family_cv': scores,
                'source_validation': metrics, 'actual_pretrained_parser_development_examples': actual}
            atomic_json(output / 'decoder_initialization_audit.json', report)
            notifier.send(f'GraphBind {mode} decoder initialization completed: {json.dumps(metrics)}. These are supplied-partial-graph reconstruction diagnostics, not actual image-to-graph accuracy. Parser examples are reported separately.')
        encoder.save()
        atomic_json(output / 'decoder_state.json', {'stage': 'completed', 'automatic_scaling': False})
        return report
    finally:
        notifier.close()


if __name__ == '__main__':
    run(json.loads(CONFIG.read_text()))

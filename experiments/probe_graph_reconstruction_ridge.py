from pathlib import Path
import hashlib
import json
import math
import torch
import torch.nn.functional as F
from experiments.train_graph_feature_probe import encode_graph, graph_view, make_decoder, prepare
from graphbind.feature_reconstruction import reconstruction_target
from graphbind.image_data import atomic_json, image_sha256

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/graph_feature_probe.json'
OUTPUT = ROOT / 'runs/graph_reconstruction_ridge_20261103'
ALPHAS = [.01, .1, 1., 10.]


def descriptors(rows, vocabulary, semantics, view, intervention='correct'):
    generator = torch.Generator().manual_seed(20261103)
    dim = semantics['objects'].shape[-1]
    projections = [torch.linalg.qr(torch.randn(dim, 64, generator=generator))[0] for _ in range(3)]
    objects = semantics['objects'].float()
    attrs = semantics['attributes'].float()
    predicates = semantics['predicates'].float()
    objects = F.normalize(objects - objects[2:].mean(0), dim=-1)
    attrs = F.normalize(attrs - attrs.mean(0), dim=-1)
    predicates = F.normalize(predicates - predicates.mean(0), dim=-1)
    result = []
    for row in rows:
        graph = graph_view(row['example'].graph, view, intervention)
        ids = {n.id: i for i, n in enumerate(graph.nodes)}
        vectors = objects[[vocabulary.object_id(n.label) for n in graph.nodes]]
        properties = torch.zeros_like(vectors)
        for i, node in enumerate(graph.nodes):
            if node.attributes:
                properties[i] = attrs[[vocabulary.attribute_id(a) for a in node.attributes]].mean(0)
        bag = F.normalize((vectors + properties).mean(0), dim=0) if len(vectors) else torch.zeros(dim)
        binding = F.normalize(((vectors @ projections[0]) * (properties @ projections[1])).mean(0), dim=0) if len(vectors) else torch.zeros(64)
        edges, histogram = torch.zeros(64), torch.zeros(len(vocabulary.predicates))
        if graph.edges:
            s = torch.tensor([ids[e.source] for e in graph.edges])
            o = torch.tensor([ids[e.target] for e in graph.edges])
            p = torch.tensor([vocabulary.predicate_id(e.predicate) for e in graph.edges])
            values = vectors + properties
            edges = F.normalize(((values[s] @ projections[0]) * (predicates[p] @ projections[2]) * (values[o] @ projections[1])).mean(0), dim=0)
            histogram = F.normalize(torch.bincount(p, minlength=len(vocabulary.predicates)).float(), dim=0)
        counts = torch.tensor([math.log1p(len(graph.nodes)), math.log1p(len(graph.edges))]) / math.log1p(704)
        result.append(torch.cat([bag, binding, edges, histogram, counts]))
    return torch.stack(result).double()


def ridge_fit(x, y, alpha):
    mean_x, mean_y = x.mean(0), y.mean(0)
    centered = x - mean_x
    kernel = centered @ centered.T
    penalty = alpha * kernel.diagonal().mean().clamp_min(1e-12)
    coefficients = torch.linalg.solve(kernel + torch.eye(len(x), dtype=x.dtype) * penalty, y - mean_y)
    return {'x': centered, 'mean_x': mean_x, 'mean_y': mean_y, 'coefficients': coefficients}


def ridge_predict(model, x):
    return model['mean_y'] + (x - model['mean_x']) @ model['x'].T @ model['coefficients']


def fve(prediction, target, training_mean):
    baseline = (target - training_mean).square().sum()
    return float(1 - (prediction - target).square().sum() / baseline)


def choose_alpha(x, y, families):
    folds = [int.from_bytes(hashlib.sha256(f.encode()).digest()[:4], 'big') % 4 for f in families]
    scores = {}
    for alpha in ALPHAS:
        error, baseline = 0., 0.
        for fold in sorted(set(folds)):
            fit = torch.tensor([f != fold for f in folds])
            test = ~fit
            model = ridge_fit(x[fit], y[fit], alpha)
            error += float((ridge_predict(model, x[test]) - y[test]).square().sum())
            baseline += float((y[test] - y[fit].mean(0)).square().sum())
        scores[alpha] = 1 - error / baseline
    return max(scores, key=scores.get), scores


@torch.inference_mode()
def latent_diagnostic(settings, rows, vocabulary, semantics):
    results = {}
    target = torch.stack([r['target'] for r in rows])
    for view in ['full', 'nodes']:
        for state in ['initial', 'trained']:
            model = make_decoder(settings, vocabulary, semantics, target.mean(0).cuda(), target.var().sqrt().cuda())
            if state == 'trained':
                payload = torch.load(Path(settings['output_dir']) / f'pooled_{view}/last.pt', weights_only=True, map_location='cpu')
                model.load_state_dict(payload['model'])
            model.eval()
            values = []
            with torch.autocast('cuda', dtype=torch.bfloat16):
                for row in rows:
                    graph = encode_graph(graph_view(row['example'].graph, view), vocabulary, model.config.max_nodes, 'cuda')
                    values.append(model.encoder(graph)[0].float().cpu())
            x = torch.stack(values)
            normalized = F.normalize(x, dim=-1)
            similarities = normalized @ normalized.T
            results[f'{view}_{state}'] = {'mean_pairwise_cosine': float(similarities[~torch.eye(len(x), dtype=torch.bool)].mean()),
                'mean_latent_channel_variance': float(x.var(0, unbiased=False).mean()),
                'mean_latent_norm': float(x.norm(dim=-1).mean())}
            del model
    return results


def run_ridge_probe():
    torch.set_num_threads(4)
    settings = json.loads(CONFIG.read_text())
    train, val, vocabulary, semantics = prepare(settings)
    rows = {'train': [train[i] for i in range(len(train))], 'val': [val[i] for i in range(len(val))]}
    results = {}
    OUTPUT.mkdir(exist_ok=True)
    for kind in ['pooled', 'spatial']:
        target = {s: torch.stack([reconstruction_target(r['tokens'], r['target'], kind, settings['grid_size']) for r in values]).double() for s, values in rows.items()}
        for view in ['full', 'nodes']:
            x = {s: descriptors(values, vocabulary, semantics, view) for s, values in rows.items()}
            alpha, cv = choose_alpha(x['train'], target['train'], [r['example'].source_group for r in rows['train']])
            model = ridge_fit(x['train'], target['train'], alpha)
            controls = {'correct': x['val'], 'reverse_spatial': descriptors(rows['val'], vocabulary, semantics, view, 'reverse_spatial'),
                'remove_spatial': descriptors(rows['val'], vocabulary, semantics, view, 'remove_spatial')}
            permuted = []
            for i, row in enumerate(rows['val']):
                j = (i + 7) % len(rows['val'])
                while rows['val'][j]['example'].source_group == row['example'].source_group:
                    j = (j + 1) % len(rows['val'])
                permuted.append(j)
            controls['wrong_graph'] = x['val'][permuted]
            report = {'alpha': alpha, 'training_family_cv_fve': cv,
                'train_fve': fve(ridge_predict(model, x['train']), target['train'], target['train'].mean(0)),
                'val': {name: {'fve': fve(ridge_predict(model, values), target['val'], target['train'].mean(0))} for name, values in controls.items()}}
            results[f'{kind}_{view}'] = report
            torch.save({'format': 'graph_descriptor_ridge_v1', 'model': model, 'vocabulary_checksum': vocabulary.fingerprint(),
                'feature_identity': train.identity, 'semantics_sha256': image_sha256(settings['semantic_vectors']),
                'train_manifest_sha256': image_sha256(Path(settings['source_run']) / 'train.jsonl'),
                'val_manifest_sha256': image_sha256(Path(settings['source_run']) / 'val.jsonl'),
                'target_contract': {'kind': kind, 'grid_size': settings['grid_size'] if kind == 'spatial' else 1,
                    'channels': target['train'].shape[-1] // (settings['grid_size'] ** 2 if kind == 'spatial' else 1),
                    'normalization': 'l2_per_feature_vector', 'graph_input': view},
                'target': kind, 'view': view, 'alpha': alpha, 'scope': 'Graph-derived descriptors only; training-family CV chooses the penalty'}, OUTPUT / f'{kind}_{view}.pt')
            print(json.dumps({kind + '_' + view: report}), flush=True)
    report = {'results': results, 'latent_diagnostic': latent_diagnostic(settings, rows['train'], vocabulary, semantics),
        'scope': 'Convex reconstruction control on supplied partial symbolic graphs. Frozen training-vocabulary label semantics; graph-derived attributed-node and directed-role features. Four-fold training-family CV only; validation never fits descriptors or penalties. No parser updates or negative annotations.'}
    atomic_json(OUTPUT / 'result.json', report)
    print(json.dumps(report['latent_diagnostic'], indent=2))
    return report


if __name__ == '__main__':
    run_ridge_probe()

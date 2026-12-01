"""Run a bounded activation-only NLA pilot on registered natural-image families."""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import torch
from torch import nn

from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.nla_graph import Attempt, NativeGraphNLA, parse_message
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.relational_optimization import valid_group_advantages
from graphbind.symbolic_audit import symbolic_alignment
from graphbind.schema import SceneGraph

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'runs/relational_reset_20261105_v26'


def cohort(settings):
    available = {p.stem for p in (CACHE / 'native_features').glob('*.pt')}
    dataset = ROOT / 'data/pretraining/external_v1'
    selected = {}

    def order(value):
        return hashlib.sha256(f"{settings['seed']}:{value}".encode()).digest()

    limits = ((settings['warm_families'], settings['online_families']), (settings['held_families'],))
    for split, sizes in zip(('train', 'val'), limits, strict=True):
        groups = defaultdict(list)
        with (dataset / f'{split}.jsonl').open() as handle:
            for line in handle:
                row = json.loads(line)
                if row['provenance']['dataset'] == 'gqa' and row['provenance']['image_sha256'] in available:
                    groups[row['source_group']].append(row)
        start = 0
        keys = sorted(groups, key=order)
        names = ('warm', 'online') if split == 'train' else ('held',)
        for name, size in zip(names, sizes, strict=True):
            subset = [min(groups[key], key=lambda row: order(row['id'])) for key in keys[start:start+size]]
            if len(subset) != size:
                raise ValueError(f'Only {len(subset)} available rows for {name}')
            selected[name] = subset
            start += size
    rows = sum(selected.values(), [])
    for keys in ([r['source_group'] for r in rows], [r['provenance']['image_sha256'] for r in rows]):
        if len(set(keys)) != len(rows):
            raise ValueError('Expected distinct families and exact image bytes')
    return selected


def attempt_row(attempt, row, model):
    message = model.message(attempt)
    return {'id': row['id'], 'family': row['source_group'],
            'image_sha256': row['provenance']['image_sha256'], 'raw': attempt.text,
            'failure': attempt.failure, 'sample_tokens': attempt.tokens.tolist(), 'message': message,
            'wire_bytes': len(message.encode()) if message is not None else None,
            'graph': attempt.graph.model_dump() if attempt.graph is not None else None}


def collect(model, rows, latents, settings, out, policy='student', draws=1, greedy=False):
    answers = []
    saved = []
    for start in range(0, len(rows), settings['batch_size']):
        block = rows[start:start+settings['batch_size']]
        chunk = latents[start:start+len(block)]
        local = []
        for j in range(draws):
            torch.manual_seed(settings['seed'] + 451 + start * 11 + j)
            attempts = model.sample(chunk, settings['cap'], settings['temperature'], policy, greedy)
            local.append(attempts)
        for row, attempts in zip(block, zip(*local, strict=True), strict=True):
            answers.extend(attempts)
            saved.extend(attempt_row(attempt, row, model) for attempt in attempts)
        atomic_json(out, saved)
        print(f'{out.stem}: {len(answers)}/{len(rows)*draws}, valid {sum(x.failure is None for x in answers)}', flush=True)
    return answers


def reuse_attempts(settings, name, rows, model, output, draws):
    source = Path(settings['replay_from'])
    contract = json.loads((source/'contract.json').read_text())
    previous = json.loads((source/'settings.json').read_text())
    for key in ('seed', 'mode', 'target', 'wire', 'batch_size', 'cap', 'temperature', 'rank', 'proxy_source', 'proxy_steps', 'proxy_lr'):
        if previous.get(key) != settings.get(key):
            raise ValueError(f'Archived generation uses different {key}')
    if (contract['native'] != NativeFeatureContract().fingerprint() or contract['prompt'] != model.prompt
            or contract['tokenizer_vocab'] != model.controller.vocabulary_checksum):
        raise ValueError('Archived generation prompt or tokenizer differs')
    data = json.loads((source/f'{name}_attempts.json').read_text())
    repeated = [row for row in rows for _ in range(draws)]
    attempts = []
    for row, archived in zip(repeated, data, strict=True):
        if (row['id'] != archived['id'] or row['provenance']['image_sha256'] != archived['image_sha256']):
            raise ValueError('Archived generation belongs to a different cohort')
        graph = SceneGraph.model_validate(archived['graph']) if archived['graph'] is not None else None
        attempt = Attempt(torch.tensor(archived['sample_tokens']), archived['raw'], graph, archived['failure'], None)
        if model.message(attempt) != archived['message']:
            raise ValueError('Archived canonical message differs')
        attempts.append(attempt)
    shutil.copy2(source/f'{name}_attempts.json', output/f'{name}_attempts.json')
    print(f'Loaded {len(attempts)} archived {name} attempts', flush=True)
    return attempts


def proxy_initialize(model, rows, latents, settings, out):
    """Teach compact serialization using the prior's own completed TRAIN scenes."""
    source_path = Path(settings['proxy_source'])
    available = {row['id']: row for row in json.loads(source_path.read_text())}
    pairs = []
    for row, latent in zip(rows, latents, strict=True):
        seed = available.get(row['id'])
        if seed is None or seed['failure'] is not None:
            continue
        if seed['image_sha256'] != row['provenance']['image_sha256']:
            raise ValueError('Proxy graph does not belong to the registered image')
        message = seed['message']
        graph = parse_message(message)
        ids = model.tokenizer.encode(message, add_special_tokens=False) + [model.eos[0]]
        if len(ids) < settings['cap']:
            pairs.append((row['id'], latent, Attempt(torch.tensor(ids), message, graph, None, None)))
    random.Random(settings['seed']).shuffle(pairs)
    if len(pairs) < 8:
        raise ValueError('Too few completed TRAIN-only proxy examples at the declared cap')
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.get('proxy_lr', 0.0001), weight_decay=0.)
    losses = []
    batch_size = 4
    for step in range(settings['proxy_steps']):
        batch = [pairs[(step*batch_size+i) % len(pairs)] for i in range(batch_size)]
        ids, images, answers = zip(*batch, strict=True)
        sequence = model.log_probabilities(images, answers, 1.0, 'student')
        loss = -sequence.sum() / sum(len(a.tokens) for a in answers)
        optimizer.zero_grad()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append({'step': step+1, 'token_ce': float(loss.detach()), 'gradient': float(grad), 'ids': ids})
        if step % 4 == 0:
            print('proxy', losses[-1], flush=True)
    temporary = out/'proxy.tmp'
    torch.save({'actor': [p.detach().cpu() for p in model.parameters()],
                'optimizer': optimizer.state_dict(), 'cpu_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state(), 'settings': settings, 'prompt': model.prompt}, temporary)
    temporary.replace(out/'proxy.pt')
    atomic_json(out/'proxy_training.json', {'source': str(source_path),
        'source_sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(), 'updates': losses,
        'scope': 'Canonical rewrites of the initial VLM’s own TRAIN generations. No source labels.'})


class Target:
    """A TRAIN-fitted affine subspace. The reported distortion uses the entire frozen field."""
    def __init__(self, values):
        values = values.float().flatten(1)
        self.mean = values.mean(0)
        residual = values - self.mean
        self.variance = residual.square().mean().item()
        eigenvalues, eigenvectors = torch.linalg.eigh((residual @ residual.T).double())
        keep = eigenvalues > eigenvalues[-1] * 1e-7
        self.basis = (eigenvectors[:, keep].float().T @ residual) / eigenvalues[keep].sqrt().float()[:, None]
        if (self.basis @ self.basis.T - torch.eye(len(self.basis))).abs().max() > 0.002:
            raise RuntimeError('Target fitting basis lost orthogonality')
        self.scale = (values.shape[1] * self.variance) ** 0.5

    def encode(self, values):
        residual = (values.float().flatten(1) - self.mean) / self.scale
        coordinates = residual @ self.basis.T
        baseline = residual.square().sum(1)
        return coordinates, baseline, (baseline - coordinates.square().sum(1)).clamp_min(0.)

    def decode(self, coordinates):
        return self.mean + self.scale * (coordinates @ self.basis)


class Reconstructor(nn.Module):
    def __init__(self, center, weight, bias):
        super().__init__()
        self.register_buffer('center', center)
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)

    @classmethod
    def fit(cls, features, targets, valid, ridge):
        x, y = features[valid], targets[valid]
        if len(x) < 4:
            raise RuntimeError('Need at least four valid warm-start messages')
        center, bias = x.mean(0), y.mean(0)
        centered = x - center
        kernel = centered @ centered.T
        lam = ridge * kernel.diag().mean().clamp_min(1e-7)
        weights = centered.T @ torch.linalg.solve(kernel + lam * torch.eye(len(x)), y-bias)
        return cls(center, weights, bias)

    def forward(self, value):
        return (value - self.center) @ self.weight + self.bias


@torch.no_grad()
def fit_reconstructor(x, y, valid, settings):
    if not settings.get('calibrate_ridge'):
        return Reconstructor.fit(x, y, valid, settings['ridge']), None
    folds = torch.arange(len(x)) % 4
    trials = []
    for ridge in (0.12, 1., 4., 16., 64.):
        predictions, targets = [], []
        for fold in range(4):
            fit, test = folds != fold, folds == fold
            decoder = Reconstructor.fit(x[fit], y[fit], valid[fit], ridge)
            # The fold mean is the independent baseline. A failed message falls back to it.
            reference = y[fit].mean(0)
            predicted = decoder(x[test]) - reference
            predictions.append(predicted * valid[test, None])
            targets.append(y[test] - reference)
        trial_x, trial_y = torch.cat(predictions), torch.cat(targets)
        cosine_numerator = (trial_x*trial_y).sum()
        norm = trial_x.square().sum().clamp_min(1e-12)
        scale = float((cosine_numerator / norm).clamp(0., 1.))
        gain = float((2*scale*cosine_numerator-scale**2*norm) / trial_y.square().sum())
        trials.append({'ridge': ridge, 'scale': scale, 'oof_residual_gain': gain})
    chosen = max(trials, key=lambda row: row['oof_residual_gain'])
    decoder = Reconstructor.fit(x, y, valid, chosen['ridge'])
    decoder.weight.mul_(chosen['scale'])
    decoder.bias.mul_(chosen['scale'])
    return decoder, {'chosen': chosen, 'trials': trials, 'folds': len(folds.unique())}


def costs(decoder, x, y, orth, baseline, valid):
    return torch.where(valid, (decoder(x)-y).square().sum(-1) + orth, baseline)


def feature_set(model, attempts, variant='graph'):
    messages = [model.message(x, variant) for x in attempts]
    return model.embed(messages), torch.tensor([x is not None for x in messages])


def update_decoder(decoder, optimizer, x, y, valid):
    loss = ((decoder(x)-y).square().sum(1) * valid).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def evaluate(model, rows, attempts, decoders, bag, encoded, out):
    draws = len(attempts) // len(rows)
    repeated = [row for row in rows for _ in range(draws)]
    x, valid = feature_set(model, attempts)
    y, base, orth = (item.repeat_interleave(draws, dim=0) for item in encoded)
    errors = {name: costs(d, x, y, orth, base, valid).tolist() for name, d in decoders.items()}
    if model.mode == 'graph':
        x_bag, _ = feature_set(model, attempts, 'bag')
        errors['bag'] = costs(bag, x_bag, y, orth, base, valid).tolist()
        x_swap, _ = feature_set(model, attempts, 'swap')
        errors['reversed'] = costs(decoders['joint'], x_swap, y, orth, base, valid).tolist()
    wrong = torch.roll(x, draws, dims=0)
    errors['wrong'] = costs(decoders['joint'], wrong, y, orth, base, valid.roll(draws)).tolist()
    details = []
    matched_edges = supplied_edges = matched_nodes = supplied_nodes = 0
    for i, (sample, row) in enumerate(zip(attempts, repeated, strict=True)):
        item = attempt_row(sample, row, model)
        item['base'] = float(base[i])
        item['losses'] = {name: es[i] for name, es in errors.items()}
        if model.mode == 'graph':
            audit = symbolic_alignment(sample.graph or SceneGraph(nodes=[]),
                                       SceneGraph.model_validate(row['graph']))['counts']
            item['partial_source_alignment'] = audit
            matched_edges += audit['matched_edges']
            supplied_edges += audit['supplied_edges']
            matched_nodes += audit['matched_label_nodes']
            supplied_nodes += audit['supplied_nodes']
        details.append(item)
    atomic_json(out, details)
    return {'attempts': len(details), 'valid': int(valid.sum()),
            'unique_messages': len({x['message'] for x in details if x['message'] is not None}),
            'mean_wire_bytes': sum(x['wire_bytes'] or 0 for x in details) / max(1, int(valid.sum())),
            'mean_sample_tokens': sum(len(x.tokens) for x in attempts) / len(attempts),
            'source_positive_nodes': [matched_nodes, supplied_nodes], 'source_positive_edges': [matched_edges, supplied_edges],
            'fve': {name: 1-sum(es)/float(base.sum()) for name, es in errors.items()},
            'subspace_ceiling_fve': 1-float(orth.sum()/base.sum())}


@torch.no_grad()
def rescore_reference(model, latents, attempts, settings, before, out):
    """Measure both policies on identical held messages and report importance-weight diagnostics."""
    inputs = [latent for latent in latents for _ in range(len(attempts)//len(latents))]
    rows = []
    for start in range(0, len(inputs), settings['batch_size']):
        stop = start + settings['batch_size']
        args = inputs[start:stop], attempts[start:stop], settings['temperature']
        old = model.log_probabilities(*args, 'reference').cpu().double()
        new = model.log_probabilities(*args, 'student').cpu().double()
        for row, ref, joint in zip(before[start:stop], old, new, strict=True):
            rows.append({'id': row['id'], 'family': row['family'], 'base': row['base'],
                         'loss': row['losses']['joint'], 'reference_logp': float(ref), 'joint_logp': float(joint)})
    atomic_json(out, rows)
    ratio = torch.tensor([r['joint_logp']-r['reference_logp'] for r in rows], dtype=torch.double).exp()
    advantage = torch.tensor([r['base']-r['loss'] for r in rows],dtype=torch.double)
    terms = (ratio-1) * advantage
    paired = [row | {'gain': float(delta)} for row,delta in zip(rows,terms,strict=True)]
    return {'gain_unclipped_mean_centered_control': family_interval(paired, 'gain', 'base', settings['seed'], 10000),
            'effective_sample_size': float(ratio.sum().square()/ratio.square().sum()),
            'mean_weight': float(ratio.mean()), 'weight_min_max': [float(ratio.min()),float(ratio.max())]}


def run(settings, out):
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(settings['seed'])
    random.seed(settings['seed'])
    out.mkdir(parents=True, exist_ok=False)
    selected = cohort(settings)
    atomic_json(out / 'settings.json', settings)
    atomic_json(out / 'selection.json', selected)
    for path in (Path(__file__), ROOT/'graphbind/nla_graph.py'):
        shutil.copy2(path, out / path.name)
    spec = NativeFeatureContract()
    source = json.loads((ROOT/'configs/relational_reset.json').read_text())
    controller = LatentGraphLM(spec.model_id, spec.revision, local_model_path=source['local_model_path'])
    model = NativeGraphNLA(controller, settings['rank'], settings['mode'], settings['target'], settings.get('wire','json'))
    atomic_json(out/'contract.json', {'native': spec.fingerprint(), 'target': settings['target'],
                                     'prompt': model.prompt, 'decoder_prompt': model.reconstruction_instruction,
                                     'graph_only': True, 'tokenizer_vocab': controller.vocabulary_checksum,
                                     'device': torch.cuda.get_device_name(), 'torch': torch.__version__})
    latents, targets = {}, {}
    for name, rows in selected.items():
        records = [feature_for(row, CACHE, spec) for row in rows]
        targets[name] = torch.stack([model.target_field(r) for r in records])
        latents[name] = [model.latents(r) for r in records]
    if settings.get('proxy_source'):
        proxy_initialize(model, selected['warm'], latents['warm'], settings, out)
    model.snapshot_reference()
    print('Loaded natural activations. Starting free native messages.', flush=True)
    if settings.get('replay_from'):
        warm = reuse_attempts(settings, 'warm', selected['warm'], model, out, 1)
    else:
        warm = collect(model, selected['warm'], latents['warm'], settings, out/'warm_attempts.json', greedy=True)
    target = Target(targets['warm'])
    encoded = {name: target.encode(v) for name, v in targets.items()}
    x, valid = feature_set(model, warm)
    torch.save({'message_features': x, 'valid': valid, 'targets_in_subspace': encoded['warm'][0]},
               out/'warm_readout_pairs.pt')
    decoder, calibration = fit_reconstructor(x, encoded['warm'][0], valid, settings)
    decoder_only = deepcopy(decoder)
    bag = None
    if model.mode == 'graph':
        bag_x, _ = feature_set(model, warm, 'bag')
        bag, bag_calibration = fit_reconstructor(bag_x, encoded['warm'][0], valid, settings)
    else:
        bag_calibration = None
    atomic_json(out/'decoder_calibration.json', {'graph_or_text': calibration, 'bag': bag_calibration})
    initial = {k: v.detach().clone() for k, v in decoder.state_dict().items()}
    checkpoint = {'target_mean': target.mean, 'target_basis': target.basis, 'target_scale': target.scale,
                  'decoder_initial': initial, 'settings': settings, 'contract': spec.fingerprint(),
                  'reference': [p.detach().cpu() for p in model.parameters('reference')],
                  'actor': [p.detach().cpu() for p in model.parameters()],
                  'target_shape': list(targets['warm'].shape[1:]),
                  'prompt': model.prompt, 'decoder_prompt': model.reconstruction_instruction,
                  'bag': bag.state_dict() if bag is not None else None}

    if settings.get('replay_from'):
        pre = reuse_attempts(settings, 'held_reference', selected['held'], model, out, 2)
    else:
        pre = collect(model, selected['held'], latents['held'], settings, out/'held_reference_attempts.json', draws=2)
    with torch.no_grad():
        summaries = {'reference': evaluate(model, selected['held'], pre, {'joint': decoder}, bag,
                                           encoded['held'], out/'held_before.json')}
    atomic_json(out/'summary.json', summaries)
    print(summaries, flush=True)
    torch.save(checkpoint, out/'initial.pt')

    beta, k = settings['kl'], settings['samples']
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['actor_lr'], weight_decay=0.)
    optimizer_joint = torch.optim.AdamW(decoder.parameters(), lr=settings['decoder_lr'])
    optimizer_frozen = torch.optim.AdamW(decoder_only.parameters(), lr=settings['decoder_lr'])
    training = []
    for step in range(settings['updates']):
        if time.monotonic()-started > settings['wall_seconds']*.86:
            break
        count = settings['update_images']
        indices = [(step*count+i) % len(selected['online']) for i in range(count)]
        rows = [selected['online'][i] for i in indices for _ in range(k)]
        inputs = [latents['online'][i] for i in indices for _ in range(k)]
        torch.manual_seed(settings['seed'] + 1000 + step)
        attempts = model.sample(inputs, settings['cap'], settings['temperature'], score=step == 0)
        torch.manual_seed(settings['seed'] + 1000 + step)
        proposals = model.sample(inputs, settings['cap'], settings['temperature'], 'reference')
        x, valid = feature_set(model, attempts)
        frozen_x, frozen_valid = feature_set(model, proposals)
        y, base, orth = (a[indices].repeat_interleave(k, dim=0) for a in encoded['online'])
        with torch.no_grad():
            loss = costs(decoder, x, y, orth, base, valid)
            ref = model.log_probabilities(inputs, attempts, settings['temperature'], 'reference')
        current = model.log_probabilities(inputs, attempts, settings['temperature'], 'student')
        replay_error = None
        if step == 0:
            replay_error = max(abs(float(lp)-a.log_probability) for lp, a in zip(current.detach(), attempts, strict=True))
            per_token_error = max(abs(float(lp)-a.log_probability)/len(a.tokens)
                                  for lp, a in zip(current.detach(), attempts, strict=True))
            atomic_json(out/'likelihood_preflight.json', {'max_sequence_nats': replay_error,
                'max_abs_sequence_error_per_token_nats': per_token_error,
                'cached_generation_vs_full_sequence_bf16': True,
                'zero_step_reference_max_nats': float((current.detach()-ref).abs().max())})
            if per_token_error > 0.015 or not torch.allclose(current.detach(), ref):
                raise RuntimeError(f'Initial sampled likelihood replay disagrees ({per_token_error:.5f} nats/token)')
        training_cost = loss + (~valid) * settings['failure_cost']
        advantages = torch.cat([valid_group_advantages(c, p, q, beta) for c, p, q in zip(
            training_cost.to(current.device).split(k), current.split(k), ref.split(k), strict=True)])
        optimizer.zero_grad()
        (advantages * current).mean().backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
        optimizer.step()
        update_decoder(decoder, optimizer_joint, x, y, valid)
        update_decoder(decoder_only, optimizer_frozen, frozen_x, y, frozen_valid)
        record = {'step': step+1, 'valid': int(valid.sum()), 'reference_valid': int(frozen_valid.sum()),
                  'loss': loss.tolist(), 'cost': training_cost.tolist(), 'advantage': advantages.cpu().tolist(),
                  'sample_log_ratio_nats': (current.detach()-ref).tolist(), 'actor_gradient': grad,
                  'replay_max_sequence_nats': replay_error, 'elapsed_s': time.monotonic()-started,
                  'student_attempts': [attempt_row(a, r, model) for a, r in zip(attempts, rows, strict=True)],
                  'reference_attempts': [attempt_row(a, r, model) for a, r in zip(proposals, rows, strict=True)]}
        training.append(record)
        atomic_json(out/'training.json', training)
        print({k: record[k] for k in ('step','valid','actor_gradient','replay_max_sequence_nats','elapsed_s')}, flush=True)
        checkpoint.update({'actor': [p.detach().cpu() for p in model.parameters()],
                           'reference': [p.detach().cpu() for p in model.parameters('reference')],
                           'decoder_joint': decoder.state_dict(), 'decoder_only': decoder_only.state_dict(),
                           'optimizer_actor': optimizer.state_dict(), 'optimizer_joint': optimizer_joint.state_dict(),
                           'optimizer_decoder_only': optimizer_frozen.state_dict(),
                           'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(),
                           'step': step+1})
        if step in (0, 7, settings['updates']-1):
            save = out / f'step{step+1:03}.pt'
            torch.save(checkpoint, save.with_suffix('.tmp'))
            save.with_suffix('.tmp').replace(save)
    if training and not (out/f'step{len(training):03}.pt').exists():
        torch.save(checkpoint, out/f'step{len(training):03}.pt')

    after = collect(model, selected['held'], latents['held'], settings, out/'held_joint_attempts.json', draws=2)
    with torch.no_grad():
        fitted = {'joint': decoder, 'decoder_only': decoder_only}
        summaries['reference_final_decoders'] = evaluate(model, selected['held'], pre, fitted, bag,
                                                         encoded['held'], out/'held_reference_final_decoders.json')
        summaries['joint_final_decoders'] = evaluate(model, selected['held'], after, fitted, bag,
                                                     encoded['held'], out/'held_joint_final_decoders.json')
        decoder.load_state_dict(initial)
        summaries['joint_initial_decoder'] = evaluate(model, selected['held'], after, {'joint': decoder}, bag,
                                                       encoded['held'], out/'held_joint_initial_decoder.json')
    before, after_fixed = (json.loads((out/name).read_text()) for name in ('held_before.json','held_joint_initial_decoder.json'))
    pairs = [{'family': b['family'], 'gain': b['losses']['joint']-a['losses']['joint'], 'base': b['base']}
             for b,a in zip(before, after_fixed, strict=True)]
    summaries['parser_gain_common_initial_decoder'] = family_interval(pairs,'gain','base',settings['seed'],10000)
    summaries['held_same_trajectory_diagnostic'] = rescore_reference(
        model, latents['held'], pre, settings, before, out/'held_reference_likelihoods.json')
    summaries['steps'] = len(training)
    summaries['elapsed_s'] = time.monotonic()-started
    atomic_json(out/'summary.json', summaries)
    print(summaries, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.output)

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import random
import shutil
import time
import torch
import torch.nn.functional as F
from PIL import Image
from .checkpoint import restore_rng
from .image_data import ImageGraphExample, atomic_json, image_sha256
from .pretraining_pilot import PilotNotifications, ram_snapshot
from .region_autoencoder import RegionParser, PretrainedGraphReconstructor, decode_region_graph, region_supervision, uniform_pairs
from .region_pretraining_data import FrozenGraphFacts, initialize_region_semantics
from .schema import Vocabulary


def load_row(path: str | Path, device: str = 'cuda') -> dict:
    row = torch.load(path, weights_only=True, map_location='cpu')
    row['example'] = ImageGraphExample.model_validate(row['example'])
    for name in ['features', 'boxes', 'gt_features', 'gt_boxes', 'training_features', 'training_boxes', 'target']:
        row[name] = row[name].to(device).float()
    return row


def instance_inputs(row: dict, mode: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if mode == 'supplied':
        return row['gt_features'], row['gt_boxes'], {n.id: i for i, n in enumerate(row['example'].graph.nodes)}
    if mode == 'training_proposals':
        return row['training_features'], row['training_boxes'], row['assignment']
    if mode == 'discovered':
        return row['features'], row['boxes'], {}
    raise ValueError('Instance mode must be supplied, training_proposals or discovered')


def detector_evidence(row: dict, boxes: torch.Tensor, vocabulary) -> tuple[torch.Tensor, torch.Tensor]:
    named = []
    for region in row['regions']:
        origins = [o for o in region['origins'] if o['model'].startswith('yolo')]
        if origins:
            origin = max(origins, key=lambda o: o['score'])
            named.append((region['box'], origin['label'], origin['score']))
    ids = torch.zeros(len(boxes), dtype=torch.long, device=boxes.device)
    scores = boxes.new_zeros(len(boxes))
    if not named:
        return ids, scores
    anchors = boxes.new_tensor([n[0] for n in named])
    intersection = (torch.minimum(boxes[:, None, 2:], anchors[None, :, 2:]) - torch.maximum(boxes[:, None, :2], anchors[None, :, :2])).clamp_min(0).prod(-1)
    a = (boxes[:, 2:] - boxes[:, :2]).prod(-1)
    b = (anchors[:, 2:] - anchors[:, :2]).prod(-1)
    iou = intersection / (a[:, None] + b[None] - intersection).clamp_min(1e-9)
    overlap, index = iou.max(-1)
    categories = torch.tensor([vocabulary.object_id(n[1]) for n in named], device=boxes.device)
    confidence = boxes.new_tensor([n[2] for n in named]).clamp(0, 1)
    ids = categories[index]
    scores = confidence[index] * (overlap >= .5)
    return ids, scores


def predict_regions(parser, row: dict, mode: str):
    features, boxes, _ = instance_inputs(row, mode)
    return parser(features, boxes, detector_evidence(row, boxes, parser.vocabulary))


def supervision_priors(parser, priors, mode, source):
    scope = 'supplied' if parser.pu_population_scope == 'source_instances' else mode
    return priors[scope][source]


def estimate_pu_priors(paths: list[str], vocabulary, multiplier: float) -> dict:
    if not 1 < multiplier <= 10:
        raise ValueError('PU prevalence multiplier must exceed one; observed-positive prevalence alone would implicitly treat unlabeled entries as negatives')
    counts = defaultdict(lambda: {'attributes': torch.zeros(len(vocabulary.attributes)),
        'predicates': torch.zeros(len(vocabulary.predicates)), 'nodes': 0, 'pairs': 0, 'records': 0})
    for path in paths:
        row = torch.load(path, weights_only=True)
        example = ImageGraphExample.model_validate(row['example'])
        for mode, key in [('supplied', 'gt_features'), ('training_proposals', 'training_features')]:
            n = len(row[key])
            if not n:
                continue
            group = counts[(mode, example.provenance['dataset'])]
            group['nodes'] += n
            group['pairs'] += n * (n - 1)
            group['records'] += 1
            for node in example.graph.nodes:
                for a in node.attributes:
                    group['attributes'][vocabulary.attribute_id(a)] += 1 / max(1, n)
            for edge in example.graph.edges:
                if edge.status == 'present':
                    group['predicates'][vocabulary.predicate_id(edge.predicate)] += 1 / max(1, n * (n - 1))
    result = {}
    for (mode, source), group in counts.items():
        values = {}
        for key, singular in [('attributes', 'attribute'), ('predicates', 'predicate')]:
            frequency = group[key] / group['records']
            prevalence = (frequency * multiplier).clamp(1e-8, 1 - 1e-6)
            values[key] = prevalence
            values[singular + '_observed'] = frequency > 0
            values[singular + '_reporting_multiplier'] = torch.where(frequency > 0, prevalence / frequency.clamp_min(1e-30), torch.full_like(frequency, multiplier))
        result.setdefault(mode, {})[source] = values
    return result


def initialize_event_biases(parser, priors: dict, mode: str):
    for key, parameter in [('attributes', parser.attribute_head.bias), ('predicates', parser.relation_head[-1].bias)]:
        probability = torch.stack([p[key] for p in priors[mode].values()]).mean(0).to(parameter.device)
        with torch.no_grad():
            parameter.copy_(torch.logit(probability))


def save_region_checkpoint(path: Path, parser, decoder, optimizer, settings: dict, signature: str,
                           phase: str, epoch: int, completed: list[str], best: float, reference=None):
    payload = {'format': 'region_graph_autoencoder_v1', 'parser': parser.state_dict(), 'decoder': decoder.state_dict(),
        'optimizer': optimizer.state_dict(), 'settings': settings, 'signature': signature, 'phase': phase, 'epoch': epoch,
        'completed': completed, 'best': best, 'vocabulary': parser.vocabulary.as_dict(),
        'vocabulary_checksum': parser.vocabulary.fingerprint(), 'siglip_revision': settings['siglip_revision'],
        'native_classifier_sha256': image_sha256(Path(settings['output_dir']) / 'native_classifier.pt'),
        'semantics_sha256': image_sha256(Path(settings['output_dir']) / 'semantics.pt'),
        'target_contract': {'kind': 'pooled', 'channels': decoder.objects.shape[-1], 'normalization': 'l2'},
        'reference': reference.state_dict() if reference is not None else None,
        'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(), 'cuda_rng': torch.cuda.get_rng_state_all()}
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def load_region_checkpoint(path: str | Path, device: str = 'cpu'):
    payload = torch.load(path, weights_only=True, map_location='cpu')
    if payload.get('format') != 'region_graph_autoencoder_v1':
        raise ValueError('Unsupported region autoencoder checkpoint format')
    vocabulary = Vocabulary(**{k: tuple(tuple(x) if isinstance(x, list) else x for x in v) for k, v in payload['vocabulary'].items()})
    if vocabulary.fingerprint() != payload['vocabulary_checksum'] or not payload.get('siglip_revision'):
        raise ValueError('Region checkpoint ontology checksum or resolved frozen revision is missing/incompatible')
    vectors = {key: payload['decoder'][key] for key in ['objects', 'attributes', 'predicates']}
    if payload['target_contract'] != {'kind': 'pooled', 'channels': vectors['objects'].shape[-1], 'normalization': 'l2'}:
        raise ValueError('Region checkpoint target shape or normalization contract differs')
    parser = RegionParser(vocabulary, payload['parser']['native_weight'], payload['parser']['native_bias'], vectors, payload['settings']['dim']).to(device)
    decoder = PretrainedGraphReconstructor(vocabulary, vectors, payload['settings']['dim'], payload['settings'].get('fact_mode', 'literal_contextual')).to(device)
    parser.load_state_dict(payload['parser'], strict=True)
    parser.native_retention_weight = payload['settings'].get('native_object_retention_weight', 0.)
    parser.pu_population_scope = payload['settings'].get('pu_population_scope', 'full_inventory')
    decoder.load_state_dict(payload['decoder'], strict=True)
    return parser, decoder, payload


def reference_policy_kl(parser, reference, prediction, ref_prediction, count: int) -> torch.Tensor:
    p = prediction.objects.float().log_softmax(-1)
    object_kl = (p.exp() * (p - ref_prediction.objects.float().log_softmax(-1))).sum()
    def binary_kl(logits, refs):
        a, b = logits.float(), refs.float()
        return a.sigmoid() * (F.logsigmoid(a) - F.logsigmoid(b)) + (-a).sigmoid() * (F.logsigmoid(-a) - F.logsigmoid(-b))
    attribute_kl = binary_kl(prediction.attributes, ref_prediction.attributes).sum()
    n = len(prediction.objects)
    pairs = uniform_pairs(n, count, prediction.objects.device)
    edge_kl = object_kl * 0
    if len(pairs):
        with torch.no_grad():
            ref_logits = reference.edges(ref_prediction, pairs)
        edge_kl = binary_kl(parser.edges(prediction, pairs), ref_logits).sum() * (n * (n - 1) / len(pairs))
    actions = n + prediction.attributes.numel() + n * (n - 1) * len(parser.vocabulary.predicates)
    return (object_kl + attribute_kl + edge_kl) / max(1, actions)


def joint_region_objective(parser, decoder, reference, row, fact_encoder, variance, priors, settings):
    features, boxes, assignment = instance_inputs(row, 'training_proposals')
    evidence = detector_evidence(row, boxes, parser.vocabulary)
    prediction = parser(features, boxes, evidence)
    with torch.no_grad():
        ref_prediction = reference(features, boxes, evidence)
    supervision, metrics = region_supervision(parser, prediction, row['example'].graph, assignment,
        supervision_priors(parser, priors, 'training_proposals', row['example'].provenance['dataset']), settings['unlabeled_pairs'])
    costs, logps = [], []
    for _ in range(settings['joint_samples']):
        graph, logp = decode_region_graph(parser, prediction, settings['chunk_pairs'], sample=True)
        costs.append((decoder(graph, fact_encoder) - row['target']).square().mean() / variance)
        logps.append(logp)
    costs, logps = torch.stack(costs), torch.stack(logps)
    if len(costs) < 2:
        raise ValueError('Joint leave-one-out policy training needs at least two independent graph samples')
    detached = costs.detach()
    baseline = (detached.sum() - detached) / (len(costs) - 1)
    policy = ((detached - baseline) * logps).mean()
    kl = reference_policy_kl(parser, reference, prediction, ref_prediction, settings['unlabeled_pairs'])
    loss = costs.mean() + policy - policy.detach() + settings['reference_kl_weight'] * kl + settings['continued_graph_weight'] * supervision
    metrics.update(reconstruction_normalized_mse=float(costs.detach().mean()), reference_kl_nats_per_action=float(kl.detach()),
        independent_samples=len(costs), phase='joint')
    return loss, metrics


@torch.inference_mode()
def assisted_validation(parser, paths, mode, priors, settings):
    parser.eval()
    totals, losses = Counter(), []
    for path in paths:
        row = load_row(path)
        if mode == 'supplied' and not row['example'].graph.nodes:
            continue
        features, boxes, assignment = instance_inputs(row, mode)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings['amp']):
            prediction = predict_regions(parser, row, mode)
            loss, metric = region_supervision(parser, prediction, row['example'].graph, assignment,
                supervision_priors(parser, priors, mode, row['example'].provenance['dataset']), settings['unlabeled_pairs'])
        totals['nodes'] += metric['supervised_nodes']
        totals['correct_nodes'] += metric['annotated_object_accuracy'] * metric['supervised_nodes']
        losses.append(float(loss))
    return {'annotation_assisted_object_accuracy': totals['correct_nodes'] / max(1, totals['nodes']),
        'supplied_nodes': totals['nodes'], 'mean_pu_objective': sum(losses) / len(losses),
        'scope': mode + ' instance-assisted diagnostic; not image-to-graph inference or a precision metric'}


@torch.inference_mode()
def decoder_validation(decoder, paths, facts, mean, settings):
    decoder.eval()
    error, denominator, wrong = 0., 0., 0.
    selected = [p for p in paths if (lambda e: e['provenance']['dataset'] in settings['decoder_sources'] and bool(e['graph']['nodes']))(torch.load(p, weights_only=True)['example'])]
    for i, path in enumerate(selected):
        row = load_row(path)
        other = load_row(selected[(i + 7) % len(selected)])
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings['amp']):
            prediction = decoder(row['example'].graph, facts)
            control = decoder(other['example'].graph, facts)
        error += float((prediction - row['target']).square().sum())
        wrong += float((control - row['target']).square().sum())
        denominator += float((row['target'] - mean).square().sum())
    return {'supplied_graph_fve': 1 - error / denominator, 'wrong_graph_fve': 1 - wrong / denominator,
        'records': len(selected), 'scope': 'Source graph reconstructor diagnostic on gqa/psg; partial PACO descriptions excluded from whole-image decoder warmup.'}


def training_signature(settings: dict) -> str:
    root = Path(__file__).resolve().parents[1]
    files = ['graphbind/region_training.py', 'graphbind/region_autoencoder.py', 'graphbind/region_pretraining_data.py', 'graphbind/region_features.py']
    identity = {'settings': {k: v for k, v in settings.items() if k != 'resume'},
        'initialization_checkpoints': {key: image_sha256(settings[key]) for key in ['initialize_parser_from', 'initialize_decoder_from'] if settings.get(key)},
        'source': {name: image_sha256(root / name) for name in files},
        'cache': image_sha256(Path(settings['output_dir']) / 'cache_manifest.json'),
        'semantics': image_sha256(Path(settings['output_dir']) / 'semantics.pt')}
    atomic_json(Path(settings['output_dir']) / 'training_identity.json', identity)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def train_region_pilot(settings: dict, preflight_only: bool = False) -> dict:
    if not settings['allow_training'] or settings['automatic_scaling'] or settings['relation_objective'] != 'nnpu_source_conditioned':
        raise ValueError('This explicit bounded pilot requires authorized training, no scaling, and named source-conditioned PU risk')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(settings['cpu_threads'])
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(settings['seed'])
    random.seed(settings['seed'])
    output = Path(settings['output_dir'])
    manifest = json.loads((output / 'cache_manifest.json').read_text())['splits']
    vocabulary, semantics, backbone = initialize_region_semantics(settings)
    facts = FrozenGraphFacts(backbone, output / 'graph_facts.pt', settings['siglip_revision'])
    parser = RegionParser(vocabulary, semantics['classifier_weights'], semantics['classifier_bias'], semantics, settings['dim']).cuda()
    parser.native_retention_weight = settings.get('native_object_retention_weight', 0.)
    parser.pu_population_scope = settings.get('pu_population_scope', 'full_inventory')
    if parser.pu_population_scope not in {'source_instances', 'full_inventory'}:
        raise ValueError('PU sampling scope must be explicitly source_instances or full_inventory')
    decoder = PretrainedGraphReconstructor(vocabulary, semantics, settings['dim'], settings.get('fact_mode', 'literal_contextual')).cuda()
    priors_cpu = estimate_pu_priors(manifest['train'], vocabulary, settings['pu_prior_multiplier'])
    priors = {mode: {source: {k: v.cuda() for k, v in values.items()} for source, values in groups.items()} for mode, groups in priors_cpu.items()}
    torch.save({'priors': priors_cpu, 'scope': 'Training-only observed-positive prevalence lower bounds with explicit multiplier. Source-conditioned nnPU-style risk assumes a reporting model; prevalence is not verified truth or binary labels.'}, output / 'pu_priors.pt')
    initialize_event_biases(parser, priors, 'supplied')
    for key, module, state_key in [('initialize_parser_from', parser, 'parser'), ('initialize_decoder_from', decoder, 'decoder')]:
        if settings.get(key):
            initialized = torch.load(settings[key], weights_only=True, map_location='cpu')
            if initialized['vocabulary_checksum'] != vocabulary.fingerprint() or initialized['siglip_revision'] != settings['siglip_revision']:
                raise ValueError('Explicit region warm-start ontology/feature revision differs')
            module.load_state_dict(initialized[state_key], strict=True)
    targets = torch.stack([torch.load(p, weights_only=True)['target'] for p in manifest['train']]).cuda()
    mean = targets.mean(0)
    variance = (targets - mean).square().mean().clamp_min(1e-8)
    optimizer = torch.optim.AdamW([{'params': parser.parameters(), 'lr': settings['learning_rate']},
        {'params': decoder.parameters(), 'lr': settings['decoder_learning_rate']}], weight_decay=.01, fused=True)
    if preflight_only:
        return region_preflight(parser, decoder, optimizer, facts, priors, manifest, settings, variance)
    signature = training_signature(settings)
    source = output / 'source'
    source.mkdir(exist_ok=True)
    for name in ['region_training.py', 'region_autoencoder.py', 'region_pretraining_data.py', 'region_features.py']:
        destination = source / name
        if not destination.exists():
            shutil.copyfile(Path(__file__).parent / name, destination)
    checkpoint = output / 'last.pt'
    if not (output / 'initial.pt').exists() and not checkpoint.exists():
        if not settings.get('preserve_event_biases', False):
            initialize_event_biases(parser, priors, 'training_proposals')
        save_region_checkpoint(output / 'initial.pt', parser, decoder, optimizer, settings, signature, 'initial', 0, [], float('inf'))
        if not settings.get('preserve_event_biases', False):
            initialize_event_biases(parser, priors, 'supplied')
    completed, reference, resume_phase, resume_epoch, best = [], None, None, 0, float('inf')
    if settings['resume'] and checkpoint.exists():
        payload = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if payload['signature'] != signature or payload['vocabulary_checksum'] != vocabulary.fingerprint():
            raise ValueError('Region checkpoint source/data/ontology signature differs; refuse resume')
        parser.load_state_dict(payload['parser'])
        decoder.load_state_dict(payload['decoder'])
        optimizer.load_state_dict(payload['optimizer'])
        completed, resume_phase, resume_epoch, best = payload['completed'], payload['phase'], payload['epoch'], payload['best']
        if payload['reference'] is not None:
            reference = deepcopy(parser).requires_grad_(False).eval()
            reference.load_state_dict(payload['reference'])
        restore_rng(payload)
    schedule = [('supplied', settings['gt_parser_epochs']), ('training_proposals', settings['proposal_parser_epochs']),
        ('decoder', settings['decoder_epochs']), ('joint', settings['joint_epochs'])]
    notifier = PilotNotifications(output, settings['telegram'])
    notifier.send('GraphBind representative optimizer pilot starting: native YOLOE visual/classifier initialization and frozen SigLIP2 graph-fact semantics. Stages: supplied-instance parser, proposal parser, graph reconstructor, then strict joint reconstruction+KL. Positive-unlabeled calibration is an explicit assumption-tested pilot; missing facts remain unlabeled. ETA follows measured epoch throughput.')
    try:
        for phase, epochs in schedule:
            if phase in completed:
                continue
            if phase == 'training_proposals' and resume_phase != phase and not settings.get('preserve_event_biases', False):
                initialize_event_biases(parser, priors, 'training_proposals')
            if phase == 'joint' and reference is None:
                reference = deepcopy(parser).requires_grad_(False).eval()
            start_epoch = resume_epoch if resume_phase == phase else 0
            for epoch in range(start_epoch, epochs):
                parser.train(phase != 'decoder')
                decoder.train(phase in {'decoder', 'joint'})
                paths = manifest['train']
                if phase in {'supplied', 'decoder'}:
                    paths = [p for p in paths if torch.load(p, weights_only=True)['example']['graph']['nodes']]
                if phase in {'decoder', 'joint'}:
                    paths = [p for p in paths if torch.load(p, weights_only=True)['example']['provenance']['dataset'] in settings['decoder_sources']]
                if phase == 'joint':
                    pools = defaultdict(list)
                    for path in paths:
                        pools[torch.load(path, weights_only=True)['example']['provenance']['dataset']].append(path)
                    quota = settings['joint_max_records'] // len(pools)
                    paths = [p for source in sorted(pools) for p in pools[source][:quota]]
                generator = torch.Generator().manual_seed(settings['seed'] + epoch + 1000 * [p for p, _ in schedule].index(phase))
                order = torch.randperm(len(paths), generator=generator).tolist()
                started, metrics, last_notification = time.monotonic(), [], 0.
                for step, index in enumerate(order):
                    memory = ram_snapshot()
                    if memory['available_ram_gib'] < settings['minimum_available_ram_gib'] or memory['swap_used_gib'] > settings['maximum_swap_used_gib']:
                        raise MemoryError('Region training memory guard reached; checkpointed epoch remains resumable')
                    row = load_row(paths[index])
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings['amp']):
                        if phase == 'decoder':
                            decoder_graph = row['example'].graph
                            if epoch >= settings['decoder_epochs'] - settings['decoder_prediction_epochs']:
                                with torch.no_grad():
                                    generated = predict_regions(parser, row, 'discovered')
                                    decoder_graph, _ = decode_region_graph(parser, generated, settings['chunk_pairs'])
                            prediction = decoder(decoder_graph, facts)
                            loss = (prediction - row['target']).square().mean() / variance
                            metric = {'reconstruction_normalized_mse': float(loss.detach())}
                        elif phase == 'joint':
                            loss, metric = joint_region_objective(parser, decoder, reference, row, facts, variance, priors, settings)
                        else:
                            features, boxes, assignment = instance_inputs(row, phase)
                            prediction = predict_regions(parser, row, phase)
                            loss, metric = region_supervision(parser, prediction, row['example'].graph, assignment,
                                supervision_priors(parser, priors, phase, row['example'].provenance['dataset']), settings['unlabeled_pairs'])
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite region autoencoder objective')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([*parser.parameters(), *decoder.parameters()], 1., error_if_nonfinite=True)
                    optimizer.step()
                    metrics.append(metric)
                    if step == 0 or (step + 1) % 64 == 0 or time.monotonic() - last_notification >= settings.get('notify_seconds', 60):
                        elapsed = time.monotonic() - started
                        remaining = (len(paths) - step - 1) + max(0, epochs - epoch - 1) * len(paths)
                        state = {'stage': phase, 'epoch': epoch + 1, 'epochs': epochs, 'step': step + 1, 'records': len(paths),
                            'seconds_per_record': elapsed / (step + 1), 'phase_eta_seconds': remaining * elapsed / (step + 1),
                            'metrics': metric, 'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30, **memory}
                        atomic_json(output / 'state.json', state)
                        print(json.dumps(state), flush=True)
                        if last_notification == 0 or time.monotonic() - last_notification >= settings.get('notify_seconds', 60):
                            notifier.send(f"GraphBind {phase} epoch {epoch + 1}/{epochs}, {step + 1}/{len(paths)} records; {elapsed / (step + 1):.3f}s/record, phase ETA {state['phase_eta_seconds'] / 60:.1f} min. Latest metrics: {json.dumps(metric)}")
                            last_notification = time.monotonic()
                if phase in {'supplied', 'training_proposals'}:
                    validation = assisted_validation(parser, manifest['val'], phase, priors, settings)
                    score = 1 - validation['annotation_assisted_object_accuracy']
                else:
                    validation = decoder_validation(decoder, manifest['val'], facts, mean, settings)
                    score = 1 - validation['supplied_graph_fve']
                result = {'phase': phase, 'epoch': epoch + 1, 'seconds': time.monotonic() - started,
                    'training_metrics_mean': {k: sum(m[k] for m in metrics) / len(metrics) for k in metrics[0] if isinstance(metrics[0][k], (int, float))},
                    'validation': validation}
                with (output / 'metrics.jsonl').open('a') as handle:
                    handle.write(json.dumps(result) + '\n')
                phase_done = epoch + 1 == epochs
                next_completed = completed + ([phase] if phase_done else [])
                improved = score < best
                best = min(best, score)
                save_region_checkpoint(checkpoint, parser, decoder, optimizer, settings, signature, phase, epoch + 1, next_completed, best, reference)
                if improved:
                    shutil.copyfile(checkpoint, output / f'best_{phase}.pt')
                facts.save()
                notifier.send(f"GraphBind {phase} epoch {epoch + 1} completed in {result['seconds'] / 60:.1f} min. Validation: {json.dumps(validation)}. Full inventories retained; this is an assisted warmup diagnostic, actual discovered-region inference follows.")
            completed.append(phase)
            resume_phase, resume_epoch, best = None, 0, float('inf')
        atomic_json(output / 'state.json', {'stage': 'training_completed', 'completed': completed, 'automatic_scaling': False})
        return {'parser': parser, 'decoder': decoder, 'facts': facts, 'vocabulary': vocabulary,
            'manifest': manifest, 'mean': mean, 'variance': variance}
    except Exception as error:
        atomic_json(output / 'state.json', {'stage': 'failed', 'error_type': type(error).__name__})
        notifier.send(f'GraphBind region pilot stopped: {type(error).__name__}. Last completed epoch/checkpoint retained; no scaling.')
        raise
    finally:
        notifier.close()


def region_preflight(parser, decoder, optimizer, facts, priors, manifest, settings, variance):
    output = Path(settings['output_dir']) / 'preflight'
    output.mkdir(exist_ok=True)
    row = load_row(manifest['train'][0])
    with Image.open(row['example'].image_path) as raw:
        image = raw.convert('RGB')
    backbone = facts.backbone
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings['amp']):
        actual_image = backbone.image({k: v.cuda() for k, v in backbone.prepare_images([image]).items()}).pooled.float()
        actual_caption = backbone.text({k: v.cuda() for k, v in backbone.prepare_text(['A photo of a scene.']).items()}).pooled.float()
    if not torch.isfinite(actual_image).all() or not torch.isfinite(actual_caption).all():
        raise ValueError('Default pretrained image/caption integration produced nonfinite outputs')
    features, boxes, assignment = instance_inputs(row, 'supplied')
    def update(current, current_decoder, opt):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings['amp']):
            prediction = current(features, boxes, detector_evidence(row, boxes, current.vocabulary))
            loss, _ = region_supervision(current, prediction, row['example'].graph, assignment,
                priors['supplied'][row['example'].provenance['dataset']], settings['unlabeled_pairs'])
            reconstructed = current_decoder(row['example'].graph, facts)
            loss = loss + (reconstructed - row['target']).square().mean() / variance
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*current.parameters(), *current_decoder.parameters()], 1.)
        opt.step()
        return float(loss.detach())
    initial = update(parser, decoder, optimizer)
    save_region_checkpoint(output / 'resume.pt', parser, decoder, optimizer, settings, 'preflight', 'supplied', 1, [], initial)
    update(parser, decoder, optimizer)
    expected = {f'p:{k}': v.detach().cpu().clone() for k, v in parser.state_dict().items()}
    expected.update({f'd:{k}': v.detach().cpu().clone() for k, v in decoder.state_dict().items()})
    payload = torch.load(output / 'resume.pt', weights_only=True, map_location='cpu')
    parser.load_state_dict(payload['parser'])
    decoder.load_state_dict(payload['decoder'])
    optimizer.load_state_dict(payload['optimizer'])
    restore_rng(payload)
    resumed = update(parser, decoder, optimizer)
    actual = {**{f'p:{k}': v for k, v in parser.state_dict().items()}, **{f'd:{k}': v for k, v in decoder.state_dict().items()}}
    difference = max(float((expected[k].to(v.device) - v).abs().max()) for k, v in actual.items())
    decoder.eval()
    with torch.no_grad():
        graph = row['example'].graph
        original = decoder(graph, facts)
        restored = decoder(type(graph).model_validate_json(graph.model_dump_json()), facts)
        shuffled = decoder(graph.model_copy(update={'nodes': list(reversed(graph.nodes)), 'edges': list(reversed(graph.edges))}), facts)
    result = {'native_gb10': True, 'initial_loss': initial, 'resumed_loss': resumed,
        'real_image_caption_forward': True, 'real_image_cached_target_cosine': float(F.cosine_similarity(actual_image, row['target'][None])),
        'exact_resume_max_parameter_difference': difference, 'json_max_abs': float((original - restored).abs().max()),
        'permutation_max_abs': float((original - shuffled).abs().max()), 'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'vocabulary_checksum': parser.vocabulary.fingerprint(), 'siglip_revision': settings['siglip_revision'],
        'scope': 'Actual frozen YOLOE region features and SigLIP2 image/text checkpoint, supervised parser+graph decoder optimizer smoke. Not held-out fidelity.'}
    if difference != 0 or result['json_max_abs'] != 0 or result['permutation_max_abs'] > 1e-5:
        raise ValueError(f'Region native continuation/boundary check failed: {result}')
    full_prediction = predict_regions(parser, row, 'training_proposals')
    full_loss, full_metrics = region_supervision(parser, full_prediction, row['example'].graph, row['assignment'],
        supervision_priors(parser, priors, 'training_proposals', row['example'].provenance['dataset']), settings['unlabeled_pairs'])
    optimizer.zero_grad(set_to_none=True)
    full_loss.backward()
    result['full_inventory_supervised_check'] = full_metrics
    if settings.get('preflight_joint_inventory', 'training_proposals') == 'supplied':
        row = {**row, 'training_features': row['gt_features'], 'training_boxes': row['gt_boxes'],
            'assignment': {n.id: i for i, n in enumerate(row['example'].graph.nodes)}}
        priors = {**priors, 'training_proposals': priors['supplied']}
        result['joint_scope'] = 'Supplied-instance inventory, retaining every supplied node/edge. Full discovered inventory receives a separate native supervised/retention gradient check.'
    if not settings.get('preserve_event_biases', False):
        initialize_event_biases(parser, priors, 'training_proposals')
    reference = deepcopy(parser).requires_grad_(False).eval()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    started = time.monotonic()
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings['amp']):
        loss, metric = joint_region_objective(parser, decoder, reference, row, facts, variance, priors, settings)
    loss.backward()
    result['joint_actor_gradient_norm'] = float(parser.object_residual.weight.grad.norm())
    result['joint_decoder_gradient_norm'] = float(decoder.semantic_readout.weight.grad.norm())
    torch.cuda.synchronize()
    result['joint_forward_backward_seconds'] = time.monotonic() - started
    result['joint_inventory_nodes'] = len(row['training_features'])
    result['joint_metrics'] = metric
    result['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
    if not torch.isfinite(loss) or min(result['joint_actor_gradient_norm'], result['joint_decoder_gradient_norm']) <= 0:
        raise ValueError('Region joint native gradient check failed')
    optimizer.step()
    save_region_checkpoint(output / 'joint_resume.pt', parser, decoder, optimizer, settings, 'preflight', 'joint', 1, [], float(loss.detach()), reference)
    def joint_update():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings['amp']):
            objective, _ = joint_region_objective(parser, decoder, reference, row, facts, variance, priors, settings)
        objective.backward()
        torch.nn.utils.clip_grad_norm_([*parser.parameters(), *decoder.parameters()], 1.)
        optimizer.step()
    joint_update()
    expected_joint = {f'p:{k}': v.detach().cpu().clone() for k, v in parser.state_dict().items()}
    expected_joint.update({f'd:{k}': v.detach().cpu().clone() for k, v in decoder.state_dict().items()})
    payload = torch.load(output / 'joint_resume.pt', weights_only=True, map_location='cpu')
    parser.load_state_dict(payload['parser'])
    decoder.load_state_dict(payload['decoder'])
    optimizer.load_state_dict(payload['optimizer'])
    restore_rng(payload)
    joint_update()
    actual_joint = {**{f'p:{k}': v for k, v in parser.state_dict().items()}, **{f'd:{k}': v for k, v in decoder.state_dict().items()}}
    result['joint_exact_resume_max_parameter_difference'] = max(float((expected_joint[k].to(v.device) - v).abs().max()) for k, v in actual_joint.items())
    if result['joint_exact_resume_max_parameter_difference'] != 0:
        raise ValueError('Exact region-policy stochastic optimizer continuation failed')
    result['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
    facts.save()
    atomic_json(output / 'result.json', result)
    print(json.dumps(result), flush=True)
    return result

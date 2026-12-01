from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import time
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from .backbones import SigLIP2Backbone
from .config import ModelConfig
from .discovery import MergeConfig, merge_regions
from .image_data import ImageGraphExample, atomic_json, image_sha256
from .pretraining_pilot import PilotNotifications
from .region_features import PretrainedRegionFeatures
from .schema import Vocabulary, normalized_label


def representative_selection(settings: dict) -> dict:
    output, data = Path(settings['output_dir']), Path(settings['data_dir'])
    output.mkdir(parents=True, exist_ok=True)
    signature = {k: settings[k] for k in ['data_dir', 'seed', 'train_per_source', 'val_per_source']}
    signature['manifests'] = {split: image_sha256(data / 'features' / f'{split}.jsonl') for split in ['train', 'val']}
    path = output / 'selection.json'
    if path.exists():
        result = json.loads(path.read_text())
        if result['signature'] != signature:
            raise ValueError('Representative cohort changed; select a new run directory')
        return result
    selected, used_families = {}, set()
    for split in ['train', 'val']:
        pools = defaultdict(list)
        with (data / 'features' / f'{split}.jsonl').open() as handle:
            for line in handle:
                record = json.loads(line)
                pools[record['example']['provenance']['dataset']].append(record)
        chosen = []
        quota = settings['train_per_source'] if split == 'train' else settings['val_per_source']
        for source in ['gqa', 'paco', 'psg']:
            ranked = sorted(pools[source], key=lambda r: hashlib.sha256(f"{settings['seed']}:{r['example']['id']}".encode()).hexdigest())
            count = 0
            for record in ranked:
                family = record['example']['source_group']
                if family in used_families:
                    continue
                used_families.add(family)
                chosen.append(record)
                count += 1
                if count == quota:
                    break
            if count != quota:
                raise ValueError(f'Insufficient distinct families for {split}/{source}')
        selected[split] = chosen
    result = {'signature': signature, 'splits': selected,
        'scope': 'Hash-random source-balanced distinct families; no largest-graph injection. Raw corpus, global split registry and annotations unchanged.'}
    atomic_json(path, result)
    return result


def match_regions(boxes: torch.Tensor, graph) -> tuple[dict[str, int], dict]:
    if any(n.box is None for n in graph.nodes):
        raise ValueError('Instance-assisted warmup requires supplied boxes for every node')
    target = torch.tensor([n.box for n in graph.nodes]).float()
    if not len(target):
        return {}, {'matched_nodes': 0, 'mean_iou': 0., 'iou_at_least_half': 0}
    intersection = (torch.minimum(target[:, None, 2:], boxes[None, :, 2:]) -
        torch.maximum(target[:, None, :2], boxes[None, :, :2])).clamp_min(0).prod(-1)
    area_t = (target[:, 2:] - target[:, :2]).prod(-1)
    area_b = (boxes[:, 2:] - boxes[:, :2]).prod(-1)
    iou = intersection / (area_t[:, None] + area_b[None] - intersection).clamp_min(1e-9)
    rows, cols = linear_sum_assignment(-iou.numpy())
    values = iou[rows, cols]
    return {graph.nodes[t].id: int(p) for t, p in zip(rows, cols) if float(iou[t, p]) >= .5}, {'matched_nodes': len(rows),
        'mean_iou': float(values.mean()), 'iou_at_least_half': int((values >= .5).sum())}


class FrozenGraphFacts:
    def __init__(self, backbone, path: str | Path, signature: str):
        self.backbone, self.path, self.signature = backbone, Path(path), signature
        if self.path.exists():
            payload = torch.load(self.path, weights_only=True)
            if payload['signature'] != signature:
                raise ValueError('Graph fact semantics cache revision mismatch')
            self.values = payload['values']
        else:
            self.values = {}

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> torch.Tensor:
        missing = sorted(set(t for t in texts if t not in self.values))
        device = next(self.backbone.parameters()).device
        tokenizer = self.backbone.processor.tokenizer
        maximum = self.backbone.net.config.text_config.max_position_embeddings
        chunks = []
        for text in missing:
            ids = tokenizer(text, add_special_tokens=False)['input_ids']
            for offset in range(0, max(1, len(ids)), maximum - 1):
                chunks.append((text, ids[offset:offset + maximum - 1] + [tokenizer.eos_token_id]))
        chunks.sort(key=lambda item: (len(item[1]), item[0]))
        sums, counts = {}, Counter()
        for start in range(0, len(chunks), 256):
            group = chunks[start:start + 256]
            data, mask, positions = pack_fact_tokens([ids for _, ids in group], maximum, tokenizer.pad_token_id, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                features = self.backbone.net.text_model(input_ids=data, attention_mask=mask,
                    position_ids=positions, return_dict=True).pooler_output.float().cpu()
            for (text, _), vector in zip(group, features):
                sums[text] = sums.get(text, torch.zeros_like(vector)) + vector
                counts[text] += 1
        for text, value in sums.items():
            self.values[text] = F.normalize(value / counts[text], dim=0).half()
        return torch.stack([self.values[text] for text in texts]).float()

    def save(self):
        destination = self.path.with_suffix('.tmp')
        torch.save({'signature': self.signature, 'values': self.values}, destination)
        destination.replace(self.path)


def pack_fact_tokens(chunks: list[list[int]], maximum: int, pad_token: int,
                     device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not chunks or maximum < 2 or any(not ids or len(ids) > maximum for ids in chunks):
        raise ValueError('Fact chunks must contain all valid tokens, including EOS, within the model context')
    length = min(maximum, max(map(len, chunks)) + 1)
    positions = torch.cat([torch.arange(length - 1), torch.tensor([maximum - 1])])
    data, masks = [], []
    for ids in chunks:
        full = ids + [pad_token] * (maximum - len(ids))
        data.append([full[i] for i in positions.tolist()])
        masks.append([int(i < len(ids)) for i in positions.tolist()])
    return (torch.tensor(data, device=device), torch.tensor(masks, device=device),
        positions.to(device)[None])


def cache_region_pilot(settings: dict) -> dict:
    from .pfrpn_discovery import PFRPNDiscovery
    torch.set_num_threads(settings['cpu_threads'])
    output = Path(settings['output_dir'])
    selection = representative_selection(settings)
    cache = output / 'cache'
    cache.mkdir(exist_ok=True)
    notifier = PilotNotifications(output, settings['telegram'])
    yolo = PretrainedRegionFeatures(settings['yolo_checkpoint'], settings['image_size'], settings['device'])
    pfrpn = PFRPNDiscovery(settings['pfrpn_config'], settings['pfrpn_checkpoint'], device=settings['device'])
    cache_identity = {**yolo.identity, 'pfrpn': pfrpn.provenance, 'version': 'region_pilot_v1',
        'siglip_revision': settings['siglip_revision']}
    signature = hashlib.sha256(json.dumps(cache_identity, sort_keys=True).encode()).hexdigest()
    path = output / 'cache_identity.json'
    if path.exists() and json.loads(path.read_text()) != cache_identity:
        raise ValueError('Region cache identity changed; select a new cache directory')
    atomic_json(path, cache_identity)
    notifier.send(f"GraphBind representative region pilot: caching {len(selection['splits']['train'])} training and {len(selection['splits']['val'])} validation images. Native pretrained YOLOE classifier features + PF-RPN regions; no forced largest graphs. ETA will use measured throughput. Separate Batch worker unchanged.")
    started, processed = time.monotonic(), 0
    total = sum(len(v) for v in selection['splits'].values())
    manifest = {}
    try:
        for split, records in selection['splits'].items():
            paths = []
            for record in records:
                example = ImageGraphExample.model_validate(record['example'])
                key = hashlib.sha256(example.id.encode()).hexdigest()
                destination = cache / f'{key}.pt'
                paths.append(str(destination))
                if destination.exists():
                    saved = torch.load(destination, weights_only=True)
                    if saved['signature'] != signature or saved['example'] != example.model_dump():
                        raise ValueError('Cached region record differs from cohort or model identity')
                    continue
                with Image.open(example.image_path) as raw:
                    image = raw.convert('RGB')
                named = yolo.image(image)
                untyped = pfrpn.predict(image)
                regions = merge_regions(named + untyped, MergeConfig())
                boxes = torch.tensor([r.box for r in regions]).float()
                target_boxes = torch.tensor([n.box for n in example.graph.nodes]).float().reshape(-1, 4)
                gt_features = yolo.pool(target_boxes, image.width, image.height)
                features = yolo.pool(boxes, image.width, image.height)
                assignment, audit = match_regions(boxes, example.graph)
                missing = [i for i, node in enumerate(example.graph.nodes) if node.id not in assignment]
                training_features = torch.cat([features, gt_features[missing]])
                training_boxes = torch.cat([boxes, target_boxes[missing]])
                for offset, index in enumerate(missing):
                    assignment[example.graph.nodes[index].id] = len(boxes) + offset
                target = torch.load(record['feature_path'], weights_only=True)
                if target['image_sha256'] != record['image_sha256'] or image_sha256(example.image_path) != record['image_sha256']:
                    raise ValueError('Image changed since frozen target extraction')
                payload = {'signature': signature, 'example': example.model_dump(), 'regions': [r.model_dump() for r in regions],
                    'features': features.half(), 'boxes': boxes, 'gt_features': gt_features.half(), 'gt_boxes': target_boxes,
                    'training_features': training_features.half(), 'training_boxes': training_boxes,
                    'training_added_ground_truth_regions': len(missing),
                    'target': F.normalize(target['pooled'].float(), dim=0), 'assignment': assignment, 'assignment_audit': audit,
                    'image_sha256': record['image_sha256']}
                temporary = destination.with_suffix('.tmp')
                torch.save(payload, temporary)
                temporary.replace(destination)
                processed += 1
                if processed == 1 or processed % 64 == 0:
                    elapsed = time.monotonic() - started
                    rate = processed / elapsed
                    remaining = total - sum((cache / f"{hashlib.sha256(r['example']['id'].encode()).hexdigest()}.pt").exists() for v in selection['splits'].values() for r in v)
                    metrics = {'stage': 'feature_caching', 'processed_this_start': processed, 'remaining': remaining,
                        'images_per_second': rate, 'eta_seconds': remaining / rate, 'last_inventory_nodes': len(regions)}
                    atomic_json(output / 'state.json', metrics)
                    print(json.dumps(metrics), flush=True)
                    notifier.send(f"GraphBind region cache: {remaining} images remaining, {rate:.2f} images/s, ETA {remaining / rate / 60:.1f} min. Every merged proposal retained; latest inventory {len(regions)} nodes.")
            manifest[split] = paths
        torch.save({'names': yolo.names, 'weights': yolo.class_weights, 'bias': yolo.class_bias,
            'identity': yolo.identity}, output / 'native_classifier.pt')
        atomic_json(output / 'cache_manifest.json', {'signature': signature, 'splits': manifest})
        atomic_json(output / 'state.json', {'stage': 'feature_cache_completed', 'records': total})
    except Exception as error:
        atomic_json(output / 'state.json', {'stage': 'feature_cache_failed', 'error_type': type(error).__name__})
        notifier.send(f'GraphBind feature cache stopped: {type(error).__name__}. Completed records retained for safe resume.')
        raise
    finally:
        yolo.close()
        notifier.close()
    return manifest


def initialize_region_semantics(settings: dict) -> tuple[Vocabulary, dict, object]:
    output = Path(settings['output_dir'])
    native = torch.load(output / 'native_classifier.pt', weights_only=True)
    original = Vocabulary.load(Path(settings['data_dir']) / 'vocabulary.json')
    objects = sorted((set(original.objects[2:]) | {normalized_label(n) for n in native['names']} | {'unknow'}) - {'<null>', '<unknown>'})
    vocabulary = Vocabulary(('<null>', '<unknown>', *objects), original.attributes, original.predicates)
    path = output / 'vocabulary.json'
    if path.exists() and Vocabulary.load(path).fingerprint() != vocabulary.fingerprint():
        raise ValueError('Region pilot ontology changed')
    vocabulary.save(path)
    backbone = SigLIP2Backbone(ModelConfig(backbone_revision=settings['siglip_revision'], backbone_tuning='frozen')).cuda().eval()
    if backbone.resolved_revision != settings['siglip_revision']:
        raise ValueError('Graph semantics require the exact resolved frozen feature revision')
    semantic_path = output / 'semantics.pt'
    if semantic_path.exists():
        semantics = torch.load(semantic_path, weights_only=True)
        if semantics['vocabulary_checksum'] != vocabulary.fingerprint() or semantics['revision'] != backbone.resolved_revision:
            raise ValueError('Region label semantics identity mismatch')
    else:
        prompts = {'objects': [f'a photo of a {n}' for n in vocabulary.objects],
            'attributes': [f'an object that is {n}' for n in vocabulary.attributes],
            'predicates': [f'an object {n} another object' for n in vocabulary.predicates]}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            semantics = {k: backbone.label_vectors(v, torch.device('cuda')).cpu() for k, v in prompts.items()}
        semantics = {k: v.clone() for k, v in semantics.items()}
        semantics['objects'][0].zero_()
        native_ids = torch.tensor([vocabulary.object_id(n) for n in native['names']])
        similarities = F.normalize(semantics['objects'].float(), dim=-1) @ F.normalize(semantics['objects'][native_ids].float(), dim=-1).T
        mapping = similarities.argmax(-1)
        exact = {normalized_label(n): i for i, n in enumerate(native['names'])}
        for i, name in enumerate(vocabulary.objects):
            if name in exact:
                mapping[i] = exact[name]
        semantics['classifier_weights'] = native['weights'][:, mapping].clone()
        semantics['classifier_bias'] = native['bias'][:, mapping].clone()
        for name in ['<null>', '<unknown>', 'unknow']:
            i = vocabulary.object_id(name)
            semantics['classifier_weights'][:, i].zero_()
            semantics['classifier_bias'][:, i] = -2. if name == 'unknow' else -1e4
        semantics.update(vocabulary_checksum=vocabulary.fingerprint(), revision=backbone.resolved_revision,
            native_mapping=mapping, exact_native_labels=len(exact), ontology_scope='Training-source labels plus a declared pretrained-model vocabulary and literal unknow; no evaluation annotations.')
        torch.save(semantics, semantic_path)
    return vocabulary, semantics, backbone

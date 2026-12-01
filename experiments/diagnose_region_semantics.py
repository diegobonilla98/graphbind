from pathlib import Path
import hashlib
import json
import math
import torch
import torch.nn.functional as F
from PIL import Image
from graphbind.backbones import SigLIP2Backbone
from graphbind.config import ModelConfig
from graphbind.features import FeatureDataset
from graphbind.image_data import atomic_json
from graphbind.schema import Vocabulary

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/pretraining_pilot_20261103_v3'
OUTPUT = ROOT / 'runs/collapse_audit_20261103/region_semantics'
REVISION = 'dd658faac399427308559e2c3ac1e99cbe43845d'
CROP_EXAMPLES_PER_SOURCE = 24


@torch.inference_mode()
def region_semantics_audit():
    torch.set_num_threads(4)
    settings = json.loads((RUN / 'config.json').read_text())
    vocabulary = Vocabulary.load(Path(settings['data_dir']) / 'vocabulary.json')
    dataset = FeatureDataset(RUN / 'val.jsonl', 'tokens')
    if dataset.identity['revision'] != REVISION:
        raise ValueError('Diagnostic must use the exact cached backbone revision')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    backbone = SigLIP2Backbone(ModelConfig(backbone_revision=REVISION, backbone_tuning='frozen')).cuda().eval()
    if backbone.resolved_revision != REVISION:
        raise ValueError('Loaded semantic model revision differs from frozen features')
    prompts = [f'a photo of a {label}' for label in vocabulary.objects[1:]]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        prototypes = backbone.label_vectors(prompts, torch.device('cuda'))
        records = []
        offsets = torch.tensor([[x, y] for x in [-.4, 0., .4] for y in [-.4, 0., .4]], device='cuda')
        for i in range(len(dataset)):
            row = dataset[i]
            nodes = [n for n in row['example'].graph.nodes if n.box is not None]
            boxes = torch.tensor([n.box for n in nodes], device='cuda')
            centers, sizes = (boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]
            grid = ((centers[:, None] + offsets[None] * sizes[:, None]) * 2 - 1)[None]
            tokens = row['tokens'].cuda().float()
            side = int(tokens.shape[0] ** .5)
            if side * side != tokens.shape[0]:
                raise ValueError('Region semantic audit requires the complete spatial patch grid')
            sampled = F.grid_sample(tokens.T.reshape(1, tokens.shape[-1], side, side), grid,
                mode='bilinear', padding_mode='border', align_corners=False)[0].permute(1, 2, 0)
            for variant, features in [('patch_mean', sampled.mean(1)),
                    ('pretrained_pool', backbone.net.vision_model.head(sampled))]:
                scores = F.normalize(features.float(), dim=-1) @ prototypes.T
                best = scores.topk(5, -1).indices + 1
                for j, node in enumerate(nodes):
                    label = vocabulary.object_id(node.label)
                    records.append({'id': row['example'].id, 'node': node.id, 'label': node.label,
                        'variant': variant, 'top1_correct': int(best[j, 0]) == label,
                        'top5_correct': bool((best[j] == label).any()),
                        'predicted_top5': [vocabulary.objects[k] for k in best[j].tolist()],
                        'smaller_than_patch': bool(sizes[j].prod() < 1 / tokens.shape[0])})
    summaries = {}
    for variant in ['patch_mean', 'pretrained_pool']:
        selected = [r for r in records if r['variant'] == variant]
        summaries[variant] = {'nodes': len(selected), **{key: sum(r[key] for r in selected) / len(selected)
            for key in ['top1_correct', 'top5_correct']}}
    report = {'summaries': summaries, 'records': records, 'revision': REVISION,
        'vocabulary_checksum': vocabulary.fingerprint(), 'prompts': prompts,
        'scope': 'Diagnostic with supplied annotation boxes, not predicted regions or an inference graph. Labels/prompts come only from the existing training vocabulary. No parser training, evaluation fitting or zero-shot graph capability is claimed.'}
    atomic_json(OUTPUT / 'report.json', report)
    print(json.dumps(summaries, indent=2))
    return report


@torch.inference_mode()
def crop_semantics_audit():
    torch.set_num_threads(4)
    settings = json.loads((RUN / 'config.json').read_text())
    vocabulary = Vocabulary.load(Path(settings['data_dir']) / 'vocabulary.json')
    dataset = FeatureDataset(RUN / 'val.jsonl', 'tokens')
    original = json.loads((OUTPUT / 'report.json').read_text())
    if original['vocabulary_checksum'] != vocabulary.fingerprint() or original['revision'] != REVISION:
        raise ValueError('Crop comparison must share the original vocabulary and model revision')
    backbone = SigLIP2Backbone(ModelConfig(backbone_revision=REVISION, backbone_tuning='frozen')).cuda().eval()
    if backbone.resolved_revision != REVISION or dataset.identity['revision'] != REVISION:
        raise ValueError('Crop comparison must use the exact frozen feature revision')
    candidates = {}
    for example in dataset.examples:
        for node in example.graph.nodes:
            if node.box is not None:
                candidates.setdefault(example.provenance['dataset'], []).append((example, node))
    selected = []
    for source, values in candidates.items():
        selected.extend(sorted(values, key=lambda x: hashlib.sha256(f'{x[0].id}:{x[1].id}'.encode()).hexdigest())[:CROP_EXAMPLES_PER_SOURCE])
    records = []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        prototypes = backbone.label_vectors(original['prompts'], torch.device('cuda'))
        for start in range(0, len(selected), 8):
            chunk = selected[start:start + 8]
            images = []
            for example, node in chunk:
                with Image.open(example.image_path) as raw:
                    image = raw.convert('RGB')
                x1, y1, x2, y2 = node.box
                left, top = math.floor(x1 * image.width), math.floor(y1 * image.height)
                right = min(image.width, max(left + 1, math.ceil(x2 * image.width)))
                bottom = min(image.height, max(top + 1, math.ceil(y2 * image.height)))
                images.append(image.crop((left, top, right, bottom)))
            inputs = {k: v.cuda() for k, v in backbone.prepare_images(images).items()}
            features = backbone.image(inputs).pooled
            best = (F.normalize(features.float(), dim=-1) @ prototypes.T).topk(5, -1).indices + 1
            for j, (example, node) in enumerate(chunk):
                target = vocabulary.object_id(node.label)
                records.append({'id': example.id, 'node': node.id, 'label': node.label,
                    'top1_correct': int(best[j, 0]) == target, 'top5_correct': bool((best[j] == target).any()),
                    'predicted_top5': [vocabulary.objects[k] for k in best[j].tolist()]})
    keys = {(r['id'], r['node']) for r in records}
    summaries = {}
    for variant in ['patch_mean', 'pretrained_pool', 'actual_crop']:
        chosen = records if variant == 'actual_crop' else [r for r in original['records'] if r['variant'] == variant and (r['id'], r['node']) in keys]
        summaries[variant] = {'nodes': len(chosen), **{k: sum(r[k] for r in chosen) / len(chosen) for k in ['top1_correct', 'top5_correct']}}
    report = {'summaries': summaries, 'records': records, 'revision': backbone.resolved_revision,
        'vocabulary_checksum': vocabulary.fingerprint(),
        'scope': f'{len(records)} deterministic source-balanced annotation-box crops, using original pixels and frozen SigLIP2. This changes the diagnostic input and uses supplied boxes; it is not graph inference, a deployed input shortcut, or an independent benchmark. No labels or prompts were fitted to evaluation examples.'}
    atomic_json(OUTPUT / 'crop_comparison.json', report)
    print(json.dumps(summaries, indent=2))
    return report


if __name__ == '__main__':
    region_semantics_audit()

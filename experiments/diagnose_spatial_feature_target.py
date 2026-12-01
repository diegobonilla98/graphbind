from pathlib import Path
import hashlib
import json
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from graphbind.backbones import SigLIP2Backbone
from graphbind.config import ModelConfig
from graphbind.features import FeatureDataset
from graphbind.image_data import atomic_json

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/pretraining_pilot_20261103_v3'
OUTPUT = ROOT / 'runs/symbolic_relations_20261103/spatial_feature_target.json'
PER_SOURCE = 2
REVISION = 'dd658faac399427308559e2c3ac1e99cbe43845d'


@torch.inference_mode()
def feature_target_audit() -> dict:
    torch.set_num_threads(4)
    dataset = FeatureDataset(RUN / 'val.jsonl', 'tokens')
    if dataset.identity['revision'] != REVISION:
        raise ValueError('Spatial feature control requires the cached backbone revision')
    selected, families = [], set()
    for source in ['gqa', 'paco', 'psg']:
        indices = [i for i, e in enumerate(dataset.examples) if e.provenance['dataset'] == source]
        chosen = []
        for index in sorted(indices, key=lambda i: hashlib.sha256(dataset.examples[i].id.encode()).hexdigest()):
            family = dataset.examples[index].source_group
            if family not in families:
                chosen.append(index)
                families.add(family)
            if len(chosen) == PER_SOURCE:
                break
        if len(chosen) != PER_SOURCE:
            raise ValueError('Insufficient distinct image families for the fixed source-balanced control')
        selected.extend(chosen)
    backbone = SigLIP2Backbone(ModelConfig(backbone_revision=REVISION, backbone_tuning='frozen')).cuda().eval()
    if backbone.resolved_revision != REVISION:
        raise ValueError('Loaded spatial-feature model revision differs from cached features')
    records, original_features = [], []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for index in selected:
            row = dataset[index]
            with Image.open(row['example'].image_path) as raw:
                image = raw.convert('RGB')
            images = [image, ImageOps.mirror(image), ImageEnhance.Brightness(image).enhance(.8)]
            inputs = {k: v.cuda() for k, v in backbone.prepare_images(images).items()}
            encoded = backbone.image(inputs)
            pooled = F.normalize(encoded.pooled.float(), dim=-1)
            original_features.append(pooled[0].cpu())
            tokens = encoded.tokens.float()
            patch_variance = (tokens[0] - tokens[0].mean(0)).square().mean().clamp_min(1e-8)
            for variant, j in [('horizontal_mirror', 1), ('brightness_0.8', 2)]:
                records.append({'id': row['example'].id, 'family': row['example'].source_group,
                    'variant': variant, 'pooled_cosine_distance': float(1 - (pooled[0] * pooled[j]).sum()),
                    'pooled_target_mse': float((pooled[0] - pooled[j]).square().mean()),
                    'patch_mse_over_original_spatial_variance': float((tokens[0] - tokens[j]).square().mean() / patch_variance),
                    'original_cached_pooled_cosine_distance': float(1 - (pooled[0].cpu() * row['target']).sum())})
    for i, index in enumerate(selected):
        wrong = (i + 1) % len(selected)
        while dataset.examples[selected[wrong]].source_group == dataset.examples[index].source_group:
            wrong = (wrong + 1) % len(selected)
        a, b = original_features[i], original_features[wrong]
        records.append({'id': dataset.examples[index].id, 'variant': 'different_image',
            'pooled_cosine_distance': float(1 - (a * b).sum()), 'pooled_target_mse': float((a - b).square().mean())})
    summaries = {v: {key: sum(r[key] for r in records if r['variant'] == v) / sum(r['variant'] == v for r in records)
        for key in ['pooled_cosine_distance', 'pooled_target_mse']} for v in ['horizontal_mirror', 'brightness_0.8', 'different_image']}
    report = {'revision': backbone.resolved_revision, 'summaries': summaries, 'records': records,
        'scope': 'Six deterministic real-image families. Mirrors reverse image-plane left/right; brightness changes preserve spatial layout. Diagnostic only: mirroring also changes text/chirality, graphs are not relabeled, no augmented training records or negative annotations are created. Feature distance is not a spatial understanding benchmark or proof of missing information.'}
    atomic_json(OUTPUT, report)
    print(json.dumps(summaries, indent=2))
    return report


if __name__ == '__main__':
    feature_target_audit()

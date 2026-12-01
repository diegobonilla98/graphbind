from pathlib import Path
import json
import time
import torch
from PIL import Image
from graphbind.backbones import make_backbone
from graphbind.config import ModelConfig
from graphbind.features import cache_image_features, write_feature_manifest
from graphbind.image_data import ImageGraphExample, atomic_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/pretraining/external_v1'
OUTPUT = DATA / 'features_preview'
MAX_PER_SPLIT = 8
BATCH_SIZE = 4


def cache_preview():
    backbone = make_backbone(ModelConfig(backbone_tuning='frozen')).to('cuda').eval()
    torch.set_float32_matmul_precision('high')
    counts = {}
    started = time.monotonic()
    for split in ['train', 'val', 'test']:
        rows = []
        with (DATA / f'{split}_in_vocabulary.jsonl').open() as handle:
            for line in handle:
                rows.append(ImageGraphExample.model_validate_json(line))
                if len(rows) == MAX_PER_SPLIT:
                    break
        records = cache_image_features(backbone, rows, OUTPUT / 'cache', False, BATCH_SIZE)
        write_feature_manifest(OUTPUT / f'{split}.jsonl', records)
        counts[split] = len(records)
    with Image.open(rows[0].image_path) as image:
        inputs = {k: v.to('cuda') for k, v in backbone.prepare_images([image.convert('RGB')]).items()}
    captions = {k: v.to('cuda') for k, v in backbone.prepare_text(['A photograph of a scene with several objects.']).items()}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        image_features = backbone.image(inputs)
        text_features = backbone.text(captions)
    if not torch.isfinite(image_features.pooled).all() or not torch.isfinite(text_features.pooled).all():
        raise ValueError('Real checkpoint produced nonfinite image/text features')
    torch.cuda.synchronize()
    result = {'counts': counts, 'device': torch.cuda.get_device_name(), 'resolved_revision': backbone.resolved_revision,
        'image_feature_shape': list(image_features.pooled.shape), 'text_feature_shape': list(text_features.pooled.shape),
        'seconds_including_initial_cache_work': time.monotonic() - started, 'training_started': False,
        'scope': 'Bounded real-image GPU feature extraction and caption inference; no optimizer steps or throughput comparison'}
    atomic_json(OUTPUT / 'validation.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    cache_preview()

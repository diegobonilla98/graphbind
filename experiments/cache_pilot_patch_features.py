from pathlib import Path
import json
import torch
from graphbind.backbones import make_backbone
from graphbind.config import ModelConfig
from graphbind.features import FeatureDataset, cache_image_features, write_feature_manifest
from graphbind.image_data import atomic_json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/pretraining_pilot_20261103_v2'
OUTPUT = ROOT / 'data/pretraining/pilot_tokens_v1'
BATCH_SIZE = 8


def cache_patches():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    backbone = make_backbone(ModelConfig(backbone_tuning='frozen')).to('cuda').eval()
    report = {}
    for split in ['train', 'val']:
        source = FeatureDataset(SOURCE / f'{split}.jsonl')
        records = cache_image_features(backbone, source.examples, OUTPUT / 'cache', True, BATCH_SIZE)
        write_feature_manifest(OUTPUT / f'{split}.jsonl', records)
        tokens = FeatureDataset(OUTPUT / f'{split}.jsonl', 'tokens')
        cosines = [float(source[i]['target'] @ tokens[i]['target']) for i in range(len(source))]
        if min(cosines) < .999:
            raise ValueError('Pooled targets changed materially during patch-token recaching')
        report[split] = {'records': len(tokens), 'token_shape': list(tokens[0]['tokens'].shape),
            'minimum_pooled_target_cosine_to_original': min(cosines)}
    atomic_json(OUTPUT / 'validation.json', {'splits': report, 'resolved_revision': backbone.resolved_revision,
        'scope': 'Same frozen image model and pooled targets; parser input explicitly changes from one pooled vector to spatial patch embeddings'})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    cache_patches()

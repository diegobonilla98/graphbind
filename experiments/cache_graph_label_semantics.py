from pathlib import Path
import json
import torch
from graphbind.backbones import SigLIP2Backbone
from graphbind.config import ModelConfig
from graphbind.image_data import atomic_json
from graphbind.schema import Vocabulary

ROOT = Path(__file__).resolve().parents[1]
VOCABULARY = ROOT / 'data/pretraining/external_v1/vocabulary.json'
OUTPUT = ROOT / 'data/pretraining/label_semantics_v1'
REVISION = 'dd658faac399427308559e2c3ac1e99cbe43845d'


@torch.inference_mode()
def cache_label_semantics() -> Path:
    OUTPUT.mkdir(exist_ok=True)
    vocabulary = Vocabulary.load(VOCABULARY)
    destination = OUTPUT / 'vectors.pt'
    if destination.exists():
        existing = torch.load(destination, weights_only=True)
        if existing['vocabulary_checksum'] != vocabulary.fingerprint() or existing['revision'] != REVISION:
            raise ValueError('Label semantic cache differs; select a versioned output directory')
        return destination
    torch.set_num_threads(4)
    model = SigLIP2Backbone(ModelConfig(backbone_revision=REVISION, backbone_tuning='frozen')).cuda().eval()
    if model.resolved_revision != REVISION:
        raise ValueError('Label semantics must use the resolved feature checkpoint revision')
    prompts = {'objects': ['an unidentified object' if p == '<unknown>' else f'a photo of a {p}' for p in vocabulary.objects],
        'attributes': [f'an object that is {p}' for p in vocabulary.attributes],
        'predicates': [f'an object {p} another object' for p in vocabulary.predicates]}
    vectors = {}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for kind, values in prompts.items():
            vectors[kind] = model.label_vectors(values, torch.device('cuda')).cpu()
    vectors['objects'][0].zero_()
    metadata = {'revision': REVISION, 'vocabulary_checksum': vocabulary.fingerprint(), 'prompts': prompts,
        'scope': 'Constant label lookup vectors from the existing training vocabulary only; independent of image inputs and evaluation annotations. Not a local object classifier.'}
    torch.save({**metadata, **vectors}, destination.with_suffix('.tmp'))
    destination.with_suffix('.tmp').replace(destination)
    atomic_json(OUTPUT / 'metadata.json', metadata)
    print(json.dumps({'path': str(destination), 'counts': {k: len(v) for k, v in vectors.items()}}))
    return destination


if __name__ == '__main__':
    cache_label_semantics()

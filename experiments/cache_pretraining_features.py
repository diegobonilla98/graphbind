from pathlib import Path
import fcntl
import json
import time
import traceback
import torch
from graphbind.backbones import make_backbone
from graphbind.config import ModelConfig
from graphbind.features import cache_image_features
from graphbind.image_data import ImageGraphExample, atomic_json, image_sha256

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/pretraining/external_v1'
OUTPUT = DATA / 'features'
BATCH_SIZE = 8
CHUNK_SIZE = 256
DEVICE = 'cuda'


def cache_all():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / 'worker.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sources = {s: DATA / f'{s}_in_vocabulary.jsonl' for s in ['train', 'val', 'test']}
    identity = {'source_manifests': {s: image_sha256(p) for s, p in sources.items()},
        'vocabulary_sha256': image_sha256(DATA / 'vocabulary.json'), 'input_kind': 'pooled', 'batch_size': BATCH_SIZE}
    identity_path = OUTPUT / 'dataset_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Feature extraction dataset changed; choose a new versioned output directory')
    atomic_json(identity_path, identity)
    started = time.monotonic()
    state = {'stage': 'loading_backbone', 'training_started': False, 'completed_splits': {}, 'started_at': time.time()}
    atomic_json(OUTPUT / 'state.json', state)
    try:
        torch.set_float32_matmul_precision('high')
        backbone = make_backbone(ModelConfig(backbone_tuning='frozen')).to(DEVICE).eval()
        state.update(resolved_revision=backbone.resolved_revision, device=torch.cuda.get_device_name())
        for split, source in sources.items():
            destination = OUTPUT / f'{split}.jsonl'
            if destination.exists():
                state['completed_splits'][split] = sum(1 for _ in destination.open())
                continue
            count, pending = 0, []
            temporary = destination.with_suffix('.tmp')
            with source.open() as handle, temporary.open('w') as writer:
                for line in handle:
                    pending.append(ImageGraphExample.model_validate_json(line))
                    if len(pending) < CHUNK_SIZE:
                        continue
                    records = cache_image_features(backbone, pending, OUTPUT / 'cache', False, BATCH_SIZE)
                    writer.writelines(json.dumps(r) + '\n' for r in records)
                    count += len(pending)
                    pending = []
                    writer.flush()
                    state.update(stage='extracting', split=split, records_written=count,
                        elapsed_seconds=time.monotonic() - started, updated_at=time.time())
                    atomic_json(OUTPUT / 'state.json', state)
                    print(json.dumps(state), flush=True)
                if pending:
                    records = cache_image_features(backbone, pending, OUTPUT / 'cache', False, BATCH_SIZE)
                    writer.writelines(json.dumps(r) + '\n' for r in records)
                    count += len(pending)
            temporary.replace(destination)
            state['completed_splits'][split] = count
        state.update(stage='completed', elapsed_seconds=time.monotonic() - started, updated_at=time.time())
        atomic_json(OUTPUT / 'state.json', state)
        print(json.dumps(state), flush=True)
    except BaseException as error:
        state.update(stage='failed', error=str(error), traceback=traceback.format_exc(), updated_at=time.time())
        atomic_json(OUTPUT / 'state.json', state)
        raise


if __name__ == '__main__':
    cache_all()

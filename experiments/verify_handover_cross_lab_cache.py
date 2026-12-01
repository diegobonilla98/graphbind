"""Verify the full cached Cornell evaluation against the locked image bytes."""
import json
from pathlib import Path

import torch

from experiments.probe_genoa_anchored_decoder import CONTRACT
from experiments.probe_handover_cross_lab import DESTINATION, cornell, read_lock
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_features import extract_native_features


@torch.inference_mode()
def run() -> dict:
    path = DESTINATION/'native_cache_verification.json'
    if path.exists():
        raise FileExistsError('Retain the completed data binding check')
    options = json.loads(SETTINGS.read_text())
    model = LatentGraphLM(CONTRACT.model_id,CONTRACT.revision,max_pixels=CONTRACT.image_side**2,
                         local_model_path=options['local_model_path'])
    records = {}
    for name,(rows,archived) in cornell(read_lock()).items():
        records[name] = []
        for row,old in zip(rows,archived,strict=True):
            actual = extract_native_features(model,Path(row['path']),CONTRACT)
            if actual.image_sha256!=row['sha256'] or actual.contract_checksum!=CONTRACT.fingerprint():
                raise ValueError('A re-extracted native tensor no longer belongs to the pinned frame')
            diff = actual.levels.float()-old.float()
            records[name].append({'sha256':actual.image_sha256,'exact':torch.equal(actual.levels,old),
                                  'max_abs':float(diff.abs().max()),'rmse':float(diff.square().mean().sqrt())})
    summary = {key:{'images':len(rows),'exact':sum(v['exact'] for v in rows),
                    'max_abs':max(v['max_abs'] for v in rows)} for key,rows in records.items()}
    atomic_json(path,{'contract':CONTRACT.fingerprint(),'summary':summary,'records':records})
    if any(row['images']!=row['exact'] for row in summary.values()):
        raise ValueError('At least one retained native target differs by value from re-extraction')
    return summary


if __name__=='__main__':
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(json.dumps(run(),indent=2))

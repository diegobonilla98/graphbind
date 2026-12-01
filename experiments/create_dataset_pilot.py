from pathlib import Path
import json
from graphbind.image_data import atomic_json
from experiments.dataset_pilot import run_pilot
from experiments.finalize_dataset_pilot import run_finalize
from experiments.audit_mixed_ownership import run_ownership_audit
from experiments.audit_canonical_duplicates import run_canonical_audit
from experiments.audit_dataset_pilot import run_audit
from experiments.export_dataset_pilot import export_pilot
from experiments.build_pilot_viewer import build_viewer


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/dataset_pilot.json'


def create_pilot(config_path: Path=CONFIG) -> dict:
    settings=json.loads(config_path.read_text());output=ROOT/settings['output_dir']
    status=run_pilot(config_path)
    if status['failures']:
        retry={**settings,'only_ids':[f['id'] for f in status['failures']],'status_filename':'status_retry.json'}
        retry_path=output/'attempts/retry_config.json';atomic_json(retry_path,retry)
        status=run_pilot(retry_path)
        if status['failures']:
            raise RuntimeError('Some selected images still failed; inspect status_retry.json and failure histories before export')
    run_finalize(config_path)
    finalized=json.loads((output/'finalized_audit.json').read_text())
    if finalized['failures'] or finalized['completed']!=settings['sample_size']:
        raise RuntimeError('Final audit did not complete every selected image; inspect finalized_audit.json')
    run_ownership_audit(config_path);run_canonical_audit(config_path);run_audit(config_path)
    manifest=export_pilot(config_path);viewer=build_viewer(config_path)
    print(json.dumps({'images':len(manifest['images']),'viewer':str(viewer),'training_ready':False}))
    return manifest


if __name__=='__main__':
    create_pilot()

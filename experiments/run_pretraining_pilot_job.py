from pathlib import Path
import fcntl
import json
import shutil
import time
import torch
from experiments.audit_pretraining_checkpoint import audit_checkpoint
from experiments.export_pretraining_predictions import export_predictions
from experiments.diagnose_image_conditioning import conditioning_audit
from experiments.audit_symbolic_relations import audit_run
from graphbind.image_data import atomic_json
from graphbind.pretraining_pilot import PilotNotifications, run_pilot

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/pretraining_pilot.json'
CPU_THREADS = 4


def run_job():
    settings = json.loads(CONFIG.read_text())
    output = Path(settings['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'training.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    shutil.copytree(ROOT / 'graphbind', output / 'source/graphbind', ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
    shutil.copytree(ROOT / 'experiments', output / 'source/experiments', ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
    torch.set_num_threads(CPU_THREADS)
    torch.set_float32_matmul_precision('high')
    state = {'stage': 'training', 'automatic_scaling': False, 'updated_at': time.time()}
    atomic_json(output / 'job_state.json', state)
    try:
        run_pilot(settings)
        state.update(stage='symbolic_graph_audit' if settings.get('symbolic_audit') else 'heldout_graph_audit', updated_at=time.time())
        atomic_json(output / 'job_state.json', state)
        if settings.get('symbolic_audit'):
            for split in ['train', 'val']:
                report = audit_run(output, split, output / 'symbolic_audit', train_reference=None)
                correct, wrong = report['totals']['correct'], report['totals']['wrong_image']
                notifications = PilotNotifications(output, settings['telegram'])
                notifications.send(f"GraphBind {output.name} {split}: BOX-FREE graph audit. Supplied edges {correct['matched_edges']}/{correct['supplied_edges']}; spatial {correct['matched_spatial_edges']}/{correct['supplied_spatial_edges']}; directed spatial without reverse {correct['matched_directional_edges_without_reverse']}/{correct['supplied_directional_edges']}. Wrong-image spatial {wrong['matched_spatial_edges']}/{wrong['supplied_spatial_edges']}. Predicted {correct['predicted_nodes']} nodes/{correct['predicted_edges']} edges. One injective symbolic alignment; partial-positive recall, not precision. No scaling.")
                notifications.close()
        else:
            audit_checkpoint(settings)
            audit_checkpoint(settings, split='train')
            conditioning_audit(run=output, output=output / 'conditioning')
        export_predictions(settings)
        if settings.get('training_prediction_diagnostic'):
            export_predictions(settings, split='train')
            if not settings.get('symbolic_audit'):
                conditioning_audit(run=output, output=output / 'conditioning', split='train')
        state.update(stage='completed', updated_at=time.time())
        atomic_json(output / 'job_state.json', state)
    except BaseException as error:
        failed_stage = state['stage']
        state.update(stage='failed', failed_stage=failed_stage, error_type=type(error).__name__, updated_at=time.time())
        atomic_json(output / 'job_state.json', state)
        notifications = PilotNotifications(output, settings['telegram'])
        notifications.send(f"GraphBind pilot workflow stopped during {failed_stage}: {type(error).__name__}. Checkpoints retained; no scaling launched.")
        notifications.close()
        raise


if __name__ == '__main__':
    run_job()

from pathlib import Path
import fcntl
import json
import torch
from graphbind.pretraining_pilot import run_pilot

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/pretraining_pilot.json'
CPU_THREADS = 4


if __name__ == '__main__':
    torch.set_num_threads(CPU_THREADS)
    torch.set_float32_matmul_precision('high')
    settings = json.loads(CONFIG.read_text())
    output = Path(settings['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'training.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run_pilot(settings)

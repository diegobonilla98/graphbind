from pathlib import Path
import experiments.run_pretraining_pilot_job as pilot_job

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [ROOT / 'configs/pretraining_symbolic_control.json', ROOT / 'configs/pretraining_symbolic.json']


if __name__ == '__main__':
    for configuration in CONFIGS:
        pilot_job.CONFIG = configuration
        pilot_job.run_job()

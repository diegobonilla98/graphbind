from pathlib import Path
import json
from graphbind.region_training import train_region_pilot

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/region_pretraining_pilot.json'
PREFLIGHT_RUN = ROOT / 'runs/region_pretraining_preflight_20261103'


if __name__ == '__main__':
    settings = json.loads(CONFIG.read_text())
    settings.update(output_dir=str(PREFLIGHT_RUN), telegram=False)
    train_region_pilot(settings, preflight_only=True)

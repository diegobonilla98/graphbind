from pathlib import Path
import json
from graphbind.region_pretraining_data import cache_region_pilot
from graphbind.region_reporting import report_region_pilot
from graphbind.region_training import train_region_pilot

CONFIG = Path(__file__).resolve().parents[1] / 'configs/region_pretraining_revised.json'


if __name__ == '__main__':
    settings = json.loads(CONFIG.read_text())
    cache_region_pilot(settings)
    report_region_pilot(train_region_pilot(settings), settings)

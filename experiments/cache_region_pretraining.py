from pathlib import Path
import json
from graphbind.region_pretraining_data import cache_region_pilot

CONFIG = Path(__file__).resolve().parents[1] / 'configs/region_pretraining_pilot.json'


if __name__ == '__main__':
    cache_region_pilot(json.loads(CONFIG.read_text()))

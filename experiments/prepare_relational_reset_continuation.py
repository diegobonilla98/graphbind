from pathlib import Path
import json
from graphbind.relational_continuation import prepare_continuation


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'runs/relational_reset_20261104_v24'
CONFIG = ROOT/'configs/relational_reset.json'


if __name__ == '__main__':
    result = prepare_continuation(SOURCE, json.loads(CONFIG.read_text()))
    print(json.dumps({key: value for key, value in result.items() if key != 'artifacts'}, indent=2))

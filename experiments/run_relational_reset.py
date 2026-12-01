from pathlib import Path
import json
from graphbind.relational_training import run_reset_cycle

CONFIG=Path(__file__).resolve().parents[1]/'configs/relational_reset.json'


if __name__=='__main__':
    run_reset_cycle(json.loads(CONFIG.read_text()))

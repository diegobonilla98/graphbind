from pathlib import Path
import json
from graphbind.bulk_corpus import prepare_corpus


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/bulk_labeling.json'


if __name__=='__main__':
    settings=json.loads(CONFIG.read_text());prepare_corpus(settings,ROOT,ROOT/settings['output_dir'])

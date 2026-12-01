from pathlib import Path
import json
import torch
from graphbind.bulk_corpus import prepare_corpus
from graphbind.discovery import MergeConfig,RegionDiscovery
from graphbind.image_data import atomic_json
from graphbind.pfrpn_discovery import PFRPNDiscovery
from graphbind.yoloe_discovery import YOLOEDiscovery


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/bulk_labeling.json'


def prepare_canary():
    settings=json.loads(CONFIG.read_text());output=ROOT/settings['output_dir']
    subset={**settings,'sample_size':settings['first_cohort_size']}
    rows=prepare_corpus(subset,ROOT,output/'canary_selection')
    config=json.loads((ROOT/settings['discovery_config']).read_text())
    torch.set_num_threads(config['cpu_threads']);torch.set_float32_matmul_precision('high')
    engine=RegionDiscovery(YOLOEDiscovery(**config['yoloe'],device=config['device'],half=config['half']),
        PFRPNDiscovery(**config['pfrpn'],device=config['device'],half=config['half']),MergeConfig(**config['merge']),parallel=False)
    try:
        for row in rows:
            path=output/'images'/row['id']/'discovery.json'
            if not path.exists():atomic_json(path,engine.discover(row['image_path']))
    finally:engine.close()


if __name__=='__main__':prepare_canary()

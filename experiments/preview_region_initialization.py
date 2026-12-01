from pathlib import Path
import json
import torch
from graphbind.image_data import atomic_json
from graphbind.pretraining_pilot import PilotNotifications
from graphbind.region_autoencoder import decode_region_graph
from graphbind.region_reporting import graph_picture
from graphbind.region_training import load_region_checkpoint, load_row, predict_regions
from graphbind.symbolic_audit import symbolic_alignment

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/region_pretraining_pilot.json'


@torch.inference_mode()
def preview_initialization():
    torch.set_num_threads(4)
    settings = json.loads(CONFIG.read_text())
    output = Path(settings['output_dir'])
    parser, _, _ = load_region_checkpoint(output / 'initial.pt', 'cuda')
    parser.eval()
    paths = json.loads((output / 'cache_manifest.json').read_text())['splits']['val']
    quota = settings['val_per_source']
    records = []
    for index in [0, quota, quota * 2]:
        row = load_row(paths[index])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = predict_regions(parser, row, 'discovered')
            graph, _ = decode_region_graph(parser, prediction, settings['chunk_pairs'])
        records.append({'id': row['example'].id, 'source': row['example'].provenance['dataset'],
            'image_path': row['example'].image_path, 'control': 'correct', 'prediction': graph.symbols_only().model_dump(),
            'symbolic_audit': symbolic_alignment(graph, row['example'].graph, exact_limit=2000, restarts=2, refinement_steps=3)})
    atomic_json(output / 'initialization_predictions.json', {'records': records,
        'scope': 'Fixed three held-out images, untrained adapters with actual pretrained native detector initialization. Not trained pilot results.'})
    graph_picture(records, output / 'initialization_predictions.png')
    notifier = PilotNotifications(output, settings['telegram'])
    notifier.send('GraphBind pretrained initialization preview on three fixed held-out images. These are BEFORE adapter training: native detections retained, unidentified regions remain unknow, graph relation heads are not yet trained. Full inventories and actual symbolic graphs saved; final trained predictions will use these same examples.', photo=output / 'initialization_predictions.png')
    notifier.close()
    print(json.dumps([{'id': r['id'], 'counts': r['symbolic_audit']['counts']} for r in records]))


if __name__ == '__main__':
    preview_initialization()

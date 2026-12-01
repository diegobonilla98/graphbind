from pathlib import Path
import json
from graphbind.latent_graph_reporting import render_semantic_graphs

CONFIG = Path(__file__).resolve().parents[1] / 'configs/concept_autoencoder_pilot.json'
PREVIEW_CONFIG = CONFIG.with_name('latent_graph_lm_pilot.json')


def review(settings: dict) -> Path:
    output = Path(settings['output_dir'])
    preview = Path(json.loads(PREVIEW_CONFIG.read_text())['output_dir'])
    records = json.loads((output / 'actual_predictions.json').read_text())['records']
    examples = []
    for index in [0, 64, 128]:
        record = records[index]
        source = json.loads((preview / (record['id'].replace(':', '_') + '_correct.json')).read_text())
        examples.append({**record, 'image_path': source['image_path']})
    destination = output / 'actual_concept_graphs.png'
    render_semantic_graphs(examples, destination,
        'Actual same-vector autoencoder: semantic concept presence',
        'Eight semantic concepts, NOT eight physical objects. No relations in this explicit coarse ablation.')
    return destination


if __name__ == '__main__':
    print(review(json.loads(CONFIG.read_text())))

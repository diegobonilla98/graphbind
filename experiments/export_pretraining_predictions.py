from pathlib import Path
import json
import shutil
import torch
from PIL import Image, ImageDraw, ImageFont
from graphbind.autoencoder_training import load_autoencoder
from graphbind.discrete import GraphBatch, hard_object_ids
from graphbind.features import FeatureDataset
from graphbind.image_data import atomic_json, image_sha256
from graphbind.pretraining_pilot import PilotNotifications, pilot_batch
from graphbind.prediction_gallery import write_prediction_gallery
from graphbind.schema import Edge, Node, SceneGraph

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/pretraining_pilot.json'
SEND_TELEGRAM = True


def export_predictions(settings: dict | None = None, split: str = 'val'):
    if split not in {'train', 'val'}:
        raise ValueError('Prediction split must be train or val')
    settings = settings or json.loads(CONFIG.read_text())
    output = Path(settings['output_dir']) / ('predictions' if split == 'val' else 'predictions_train')
    output.mkdir(exist_ok=True)
    snapshot = output / 'checkpoint_snapshot.pt'
    shutil.copyfile(Path(settings['output_dir']) / 'last.pt', snapshot)
    model, payload = load_autoencoder(snapshot, 'cuda')
    model.eval()
    dataset = FeatureDataset(Path(settings['output_dir']) / f'{split}.jsonl', settings.get('input_kind', 'pooled'))
    chosen = {}
    for i, example in enumerate(dataset.examples):
        chosen.setdefault(example.provenance['dataset'], i)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
    panel = Image.new('RGB', (1100, 420 * len(chosen)), 'white')
    results, gallery = [], []
    for position, (source, index) in enumerate(chosen.items()):
        row = dataset[index]
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            h, boxes = model.parser.encode_states(pilot_batch(row, 'cuda'))
            scores, presence = model.parser.classify(h)
            objects = hard_object_ids(scores, presence)[0]
            attributes = model.parser.attribute_head(h)[0] > 0
            ids = objects.nonzero().flatten().tolist()
            mapping = {slot: f'n{i}' for i, slot in enumerate(ids)}
            nodes = [Node(id=mapping[slot], label=model.vocabulary.objects[int(objects[slot])],
                attributes=[model.vocabulary.attributes[a] for a in attributes[slot].nonzero().flatten().tolist()]) for slot in ids]
            edges = []
            active = objects != 0
            for start in range(0, len(objects), settings['chunk_rows']):
                end = min(len(objects), start + settings['chunk_rows'])
                if not bool(active[start:end].any()):
                    continue
                logits = model.parser.relation_rows(h, boxes, start, end, True)[0]
                legal = active[start:end, None] & active[None]
                legal &= torch.arange(start, end, device='cuda')[:, None] != torch.arange(len(objects), device='cuda')[None]
                for s, o, p in ((logits > 0) & legal[..., None]).nonzero().tolist():
                    edges.append(Edge(source=mapping[s + start], target=mapping[o], predicate=model.vocabulary.predicates[p]))
        graph = SceneGraph(nodes=nodes, edges=edges)
        restored = SceneGraph.model_validate_json(graph.model_dump_json())
        batch = GraphBatch.from_graphs([graph], model.vocabulary, max(1, len(nodes)), 'cuda')
        roundtrip = GraphBatch.from_graphs([restored], model.vocabulary, max(1, len(nodes)), 'cuda')
        previous_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('highest')
        with torch.inference_mode():
            encoded = model.decode_graph(batch)
            rebuilt = model.decode_graph(roundtrip)
            permuted = model.decode_graph(batch.permute(torch.arange(batch.objects.shape[1] - 1, -1, -1, device='cuda')))
        torch.set_float32_matmul_precision(previous_precision)
        result = {'id': row['example'].id, 'checkpoint_epoch': payload['epoch'], 'checkpoint_sha256': image_sha256(snapshot),
            'split': split,
            'image_path': row['example'].image_path,
            'prediction_boxes': {mapping[slot]: [float(v) for v in boxes[0, slot]] for slot in ids},
            'graph': graph.model_dump(), 'annotation': row['example'].graph.model_dump(),
            'json_roundtrip_max_abs': float((encoded - rebuilt).abs().max()),
            'node_permutation_max_abs': float((encoded - permuted).abs().max()),
            'scope': 'Actual BF16 parser output; graph decoder is not trained by parser pretraining',
            'predicted_nodes': len(nodes), 'predicted_edges': len(edges), 'truncated_nodes': 0, 'truncated_edges': 0}
        atomic_json(output / f'{source}.json', result)
        gallery.append(result)
        with Image.open(row['example'].image_path) as image:
            image = image.convert('RGB')
            image.thumbnail((530, 360))
        for column, title, displayed in [(0, 'Partial source annotation', row['example'].graph.nodes), (1, 'Actual predicted graph', nodes)]:
            copy = image.copy()
            draw = ImageDraw.Draw(copy)
            for n in list(displayed)[:8]:
                box = n.box if column == 0 else tuple(float(v) for v in boxes[0, ids[int(n.id[1:])]].float())
                if box:
                    coords = (box[0] * copy.width, box[1] * copy.height, box[2] * copy.width, box[3] * copy.height)
                    draw.rectangle(coords, outline='#e74c3c', width=2)
                    draw.text((coords[0], coords[1]), n.label, font=font, fill='#e74c3c')
            panel.paste(copy, (column * 550, position * 420 + 45))
            ImageDraw.Draw(panel).text((column * 550 + 5, position * 420 + 8), f'{source}: {title} ({len(displayed)} nodes)', font=font, fill='black')
        results.append({k: v for k, v in result.items() if k not in {'graph', 'annotation', 'prediction_boxes'}})
    path = output / 'examples.png'
    panel.save(path)
    atomic_json(output / 'summary.json', {'results': results, 'overlay_limit': 'First eight nodes for readability; JSON graphs remain complete'})
    write_prediction_gallery(output / 'index.html', gallery, Path(settings['output_dir']).name + ' — actual image-to-graph predictions')
    notifications = PilotNotifications(Path(settings['output_dir']), SEND_TELEGRAM)
    notifications.send(f'GraphBind actual {split} parser outputs beside partial source annotations. Overlays show up to eight nodes; complete graphs are retained. This is not a trained reconstruction benchmark.', photo=path)
    notifications.close()
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    export_predictions()

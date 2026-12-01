from collections import Counter
from pathlib import Path
import base64
import hashlib
import html
import io
import json
from PIL import Image, ImageDraw, ImageFont
from graphbind.image_data import atomic_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/pretraining/external_v1'
OUTPUT = ROOT / 'runs/pretraining_review_20261103'
COLORS = ['#e74c3c', '#168eea', '#19b77b', '#a958e5', '#e89400', '#ed4d92']


def preview(data: Path = DATA, output: Path = OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    selected = {d: [] for d in ['gqa', 'paco', 'psg']}
    source_counts = Counter()
    for split in ['train', 'val', 'test']:
        with (data / f'{split}.jsonl').open() as handle:
            for line in handle:
                row = json.loads(line)
                dataset = row['provenance']['dataset']
                source_counts[dataset] += 1
                selected[dataset].append((hashlib.sha256(('preview-v1:' + row['id']).encode()).hexdigest(), row))
    cards, examples = [], []
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
    for dataset, candidates in selected.items():
        for _, row in sorted(candidates, key=lambda x: x[0])[:2]:
            name = row['id'].replace(':', '_')
            graph = row['graph']
            nodes = {n['id']: n for n in graph['nodes']}
            edges = graph['edges'][:6]
            focused = list(dict.fromkeys([e[k] for e in edges for k in ['source', 'target']]))
            if not focused:
                focused = list(nodes)[:6]
            with Image.open(row['image_path']) as source:
                image = source.convert('RGB')
                image.thumbnail((900, 700))
            draw = ImageDraw.Draw(image)
            legend = []
            for index, identity in enumerate(focused):
                node = nodes[identity]
                color = COLORS[index % len(COLORS)]
                box = node.get('box')
                if box:
                    x1, y1, x2, y2 = box
                    coords = (x1 * image.width, y1 * image.height, x2 * image.width, y2 * image.height)
                    draw.rectangle(coords, outline=color, width=3)
                    tag = str(index + 1)
                    draw.rectangle((coords[0], coords[1], coords[0] + 24, coords[1] + 20), fill=color)
                    draw.text((coords[0] + 4, coords[1] + 1), tag, fill='white', font=font)
                legend.append(f'{index + 1}: {node["label"]} [source ID {identity}] — {", ".join(node["attributes"])}')
            path = output / f'{name}.jpg'
            image.save(path, quality=90)
            payload = io.BytesIO()
            image.save(payload, format='JPEG', quality=85)
            uri = 'data:image/jpeg;base64,' + base64.b64encode(payload.getvalue()).decode()
            atomic_json(output / f'{name}.json', row)
            numbers = {identity: i + 1 for i, identity in enumerate(focused)}
            edge_lines = [f'{numbers[e["source"]]} {nodes[e["source"]]["label"]} → {e["predicate"]} → {numbers[e["target"]]} {nodes[e["target"]]["label"]}' for e in edges]
            contents = html.escape('\n'.join(legend + [''] + edge_lines))
            cards.append(f'<article><h2>{html.escape(row["id"])} · {row["split"]}</h2><p>{len(nodes)} nodes / {len(graph["edges"])} edges. Overlay focuses on the first six edges; the complete graph is below.</p><img src="{uri}"><pre>{contents}</pre><details><summary>Complete source record</summary><pre>{html.escape(json.dumps(row,indent=2))}</pre></details></article>')
            examples.append({'id': row['id'], 'dataset': dataset, 'split': row['split'], 'image_path': row['image_path'],
                'preview_path': str(path), 'record_path': str(output / f'{name}.json'), 'nodes': len(nodes), 'edges': len(graph['edges'])})
    page = '<!doctype html><meta charset="utf-8"><title>External pretraining review</title><style>body{font:16px system-ui;background:#f5f5f5;color:#222;max-width:1100px;margin:40px auto}article{background:white;padding:24px;margin:24px 0;border-radius:10px}img{max-width:100%}pre{white-space:pre-wrap;font-size:14px}summary{cursor:pointer}</style><h1>External pretraining source review</h1><p>Six deterministic examples, two per source. These annotations have not been approved. Missing facts remain unannotated. Numbers identify separate physical instances; they are never embedding features.</p>' + ''.join(cards)
    (output / 'index.html').write_text(page)
    atomic_json(output / 'examples.json', {'selection': 'Two smallest SHA256(preview-v1:source_id) values per dataset across all prepared splits',
        'available_records': dict(source_counts), 'examples': examples, 'training_started': False})
    print(json.dumps(examples, indent=2))


if __name__ == '__main__':
    preview()

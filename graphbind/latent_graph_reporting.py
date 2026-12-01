from pathlib import Path
import html
import json
import textwrap
from PIL import Image, ImageDraw, ImageFont
from .schema import SceneGraph


def render_semantic_graphs(records: list[dict], destination: Path, title: str,
                           scope: str = 'Pretrained baseline; partial semantic scope.') -> None:
    width, column, height = len(records) * 500, 500, 1900
    canvas = Image.new('RGB', (width, height), '#f8f8f8')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
    heading = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    draw.text((12, 8), title, fill='black', font=heading)
    cards = []
    bottom = 0
    for i, record in enumerate(records):
        x = i * column + 12
        with Image.open(record['image_path']) as source:
            picture = source.convert('RGB')
            picture.thumbnail((475, 330))
        canvas.paste(picture, (x, 65))
        graph = SceneGraph.model_validate(record['prediction'])
        lines = [record['id'], f'{len(graph.nodes)} nodes, {len(graph.edges)} directed edges',
            scope, '']
        lines.extend(f"{n.id}: {n.label}" + (f" [{', '.join(n.attributes)}]" if n.attributes else '') for n in graph.nodes)
        labels = {n.id: n.label for n in graph.nodes}
        lines.append('')
        lines.extend(f'{e.source} {labels[e.source]} --{e.predicate}--> {e.target} {labels[e.target]}' for e in graph.edges)
        y = 410
        for line in lines:
            for part in textwrap.wrap(line, width=49) or ['']:
                if y < height - 24:
                    draw.text((x, y), part, fill='black', font=font)
                y += 19
        if y >= height - 24:
            draw.text((x, height - 22), 'Full graph in JSON/HTML; display continues there.', fill='black', font=font)
        bottom = max(bottom, y + 28)
        cards.append(f"<article><h2>{html.escape(record['id'])}</h2><p>{html.escape(scope)}</p><img src='{html.escape(Path(record['image_path']).absolute().as_uri(), quote=True)}'>"
            f"<p>{len(graph.nodes)} nodes, {len(graph.edges)} edges. Complete symbolic graph:</p><pre>{html.escape(json.dumps(graph.model_dump(), indent=2))}</pre></article>")
    canvas.crop((0, 0, width, min(height, bottom))).save(destination)
    destination.with_suffix('.html').write_text("<!doctype html><meta charset='utf-8'><title>" + html.escape(title) + "</title>"
        "<style>body{font:16px system-ui;max-width:1100px;margin:auto}article{padding:20px;margin:20px;background:#f7f7f7}"
        "img{max-width:600px;max-height:420px}pre{white-space:pre-wrap}</style><h1>" + html.escape(title) + '</h1>' + ''.join(cards))

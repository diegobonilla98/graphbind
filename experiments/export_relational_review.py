from pathlib import Path
import base64
import io
import json
import textwrap
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/pretraining_spatial_order_20261103_v11'


def export_relational_review(run: Path = RUN) -> Path:
    chosen = []
    for split in ['val', 'train']:
        path = run / 'symbolic_audit' / f'{run.name}_{split}_graphs.jsonl'
        if not path.exists():
            raise FileNotFoundError(f'Complete the symbolic audit before exporting the relational review: {path}')
        seen = set()
        for line in path.open():
            row = json.loads(line)
            source = row['id'].split(':')[0]
            if source in seen:
                continue
            seen.add(source)
            with Image.open(row['image_path']) as raw:
                image = raw.convert('RGB')
                image.thumbnail((850, 700))
                stream = io.BytesIO()
                image.save(stream, format='JPEG', quality=88)
            chosen.append({**row, 'split': split, 'image': 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode()})
    page = '''<!doctype html><meta charset="utf-8"><title>Relational graph review</title>
<style>body{font:15px system-ui;margin:24px;color:#24313c;background:#f6f7f9}main{display:grid;grid-template-columns:minmax(320px,.8fr) minmax(480px,1.3fr);gap:24px}img{width:100%;max-height:80vh;object-fit:contain}section{background:white;padding:18px;border-radius:8px}button,select,input{padding:8px;margin:4px;border:1px solid #bdc8d0;border-radius:5px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:7px;border-bottom:1px solid #e2e6e9}.scroll{max-height:35vh;overflow:auto}pre{white-space:pre-wrap}@media(max-width:950px){main{display:block}}</style>
<h1>Actual image → relational graph predictions</h1><p>Coordinates are excluded from this review. Source graphs are partial. Predictions are unverified; training examples measure memorization, and validation examples measure held-out behavior. Every node retains its own identity.</p>
<select id="scene"></select><select id="view"><option value="prediction">Actual prediction</option><option value="annotation">Partial source annotation</option></select><input id="search" placeholder="Filter labels, IDs or predicates"><button id="download">Download complete graph</button><p id="counts"></p>
<main><section><img id="photo"><p id="scope"></p></section><section><h2>Distinct node instances</h2><div class="scroll"><table><thead><tr><th>ID</th><th>Label</th><th>Attributes</th></tr></thead><tbody id="nodes"></tbody></table></div><h2>Directed relationships</h2><p>Read each row as subject → predicate → object.</p><div class="scroll"><table><thead><tr><th>Subject ID / label</th><th>Predicate</th><th>Object ID / label</th></tr></thead><tbody id="edges"></tbody></table></div><button id="prev">Previous 200</button><button id="next">Next 200</button><span id="pagination"></span><details><summary>Complete graph JSON</summary><pre id="json"></pre></details></section></main>
<script>const data=DATA_PAYLOAD,$=id=>document.getElementById(id);let page=0;
data.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.split+' · '+r.id;$('scene').append(o)});
function current(){return data[+$('scene').value]};function graph(){return current()[$('view').value]};
function row(table,values){const tr=document.createElement('tr');values.forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td)});table.append(tr)};
function render(){const r=current(),g=graph(),q=$('search').value.toLowerCase(),map=Object.fromEntries(g.nodes.map(n=>[n.id,n]));$('photo').src=r.image;$('scope').textContent=r.split==='train'?'Training-set diagnostic: this is not held-out performance.':'Held-out validation image: no annotation is provided to the prediction path.';$('counts').textContent=`${g.nodes.length} nodes and ${g.edges.length} directed edges. All records are retained; filtering and pagination change only the display.`;$('nodes').replaceChildren();g.nodes.filter(n=>(n.id+' '+n.label+' '+n.attributes.join(' ')).toLowerCase().includes(q)).forEach(n=>row($('nodes'),[n.id,n.label,n.attributes.join(', ')]));const edges=g.edges.filter(e=>(e.source+' '+map[e.source].label+' '+e.predicate+' '+e.target+' '+map[e.target].label).toLowerCase().includes(q));page=Math.max(0,Math.min(page,Math.ceil(edges.length/200)-1));$('edges').replaceChildren();edges.slice(page*200,(page+1)*200).forEach(e=>row($('edges'),[e.source+' / '+map[e.source].label,e.predicate,e.target+' / '+map[e.target].label]));$('pagination').textContent=`Showing ${edges.length? page*200+1:0}–${Math.min(edges.length,(page+1)*200)} of ${edges.length} matching edges`;$('json').textContent=JSON.stringify(g,null,2)};
['scene','view','search'].forEach(k=>$(k).oninput=()=>{page=0;render()});$('prev').onclick=()=>{page--;render()};$('next').onclick=()=>{page++;render()};$('download').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(graph(),null,2)],{type:'application/json'}));a.download=current().id.replace(':','_')+'_'+$('view').value+'.json';a.click();URL.revokeObjectURL(a.href)};render();</script>'''
    destination = run / 'relational_review.html'
    destination.write_text(page.replace('DATA_PAYLOAD', json.dumps(chosen).replace('<', '\\u003c')))
    examples = [r for r in chosen if r['split'] == 'val']
    panel = Image.new('RGB', (1600, 450 * len(examples)), 'white')
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
    for i, record in enumerate(examples):
        top = i * 450
        with Image.open(record['image_path']) as raw:
            image = raw.convert('RGB')
            image.thumbnail((350, 365))
        panel.paste(image, (0, top + 35))
        draw.text((5, top + 8), record['id'] + ' — held-out image', font=font, fill='black')
        for kind, x, width, title in [('annotation', 365, 62, 'Partial supplied graph'),
                ('prediction', 935, 72, 'Actual prediction — unverified')]:
            graph = record[kind]
            nodes = {n['id']: n['label'] for n in graph['nodes']}
            draw.text((x, top + 8), f"{title}: {len(nodes)} nodes / {len(graph['edges'])} edges", font=font, fill='black')
            y = top + 40
            facts, profiles = [], set()
            for family in [{'to the left of'}, {'to the right of'}, {'above'}, {'below'},
                    {'part of', 'wearing', 'on', 'of'}, None]:
                for edge in graph['edges']:
                    profile = (nodes[edge['source']], edge['predicate'], nodes[edge['target']])
                    if (family is None or edge['predicate'] in family) and profile not in profiles:
                        facts.append(edge)
                        profiles.add(profile)
                        if family is not None or len(facts) >= 8:
                            break
                if len(facts) >= 8:
                    break
            if not facts:
                draw.text((x, y), 'No asserted edges in this record.', font=font, fill='#384b60')
            for edge in facts:
                text = f"{edge['source']}:{nodes[edge['source']]} → {edge['predicate']} → {edge['target']}:{nodes[edge['target']]}"
                for line in textwrap.wrap(text, width=width):
                    draw.text((x, y), line, font=font, fill='#384b60')
                    y += 19
                y += 6
        draw.text((365, top + 418), 'Display: up to eight varied facts per graph. All nodes and edges are retained in the interactive review.', font=font, fill='#526474')
    panel.save(run / 'relational_examples.png')
    print(destination)
    return destination


if __name__ == '__main__':
    export_relational_review()

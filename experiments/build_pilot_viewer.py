from io import BytesIO
from pathlib import Path
import base64
import json
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/dataset_pilot.json"


def build_viewer(config_path: Path=CONFIG) -> Path:
    settings=json.loads(config_path.read_text());output=ROOT/settings['output_dir']
    records=[]
    for path in sorted((output/settings.get('export_stage','reviewed')).glob('*.json')):
        row=json.loads(path.read_text())
        with Image.open(row['image_path']) as source:
            image=source.convert('RGB');image.thumbnail((1024,1024));buffer=BytesIO();image.save(buffer,'JPEG',quality=88)
        records.append({'id':path.stem,'image':'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode(),
            'annotation':row['annotation'],'regions':row['regions'],
            'instances':row['visual_review']['corrections']['instances'],
            'findings':row['visual_review']['corrections']['findings']})
    data=json.dumps(records).replace('</','<\\/')
    document='''<!doctype html><html><head><meta charset="utf-8"><title>GraphBind · 15-image dataset audit</title>
<style>body{font:15px system-ui;margin:0;color:#142234;background:#f7f8fa}header{padding:20px 28px;background:white;border-bottom:1px solid #d6dce4}h1{font-size:24px;margin:0 0 8px}small{color:#536277}main{display:grid;grid-template-columns:minmax(500px,1.5fr) minmax(350px,1fr);gap:20px;padding:20px}section{background:white;padding:18px;border:1px solid #d6dce4;border-radius:8px}canvas{width:100%;height:auto;background:#eee}select,input,button{font:inherit;padding:8px;margin:5px}#nodes{max-height:310px;overflow:auto;border-top:1px solid #ddd}.node{display:block;width:100%;text-align:left;background:white;border:0;border-bottom:1px solid #eef;padding:8px;cursor:pointer}.node:hover{background:#eaf4ff}pre{white-space:pre-wrap;font:13px ui-monospace,monospace;line-height:1.5}#edges{max-height:350px;overflow:auto}h2{font-size:18px}a{color:#146cc9}@media(max-width:900px){main{grid-template-columns:1fr}}</style></head><body>
<header><h1>GraphBind — inspect the 15-image pilot</h1><small>Model-generated development drafts. All regions are retained. No human approval or training is implied.</small><br><select id="images"></select><span id="counts"></span></header>
<main><section><canvas id="canvas"></canvas><p><small>Click a listed node to see its box (blue) and selected relation targets (orange). Coordinates and detector scores remain outside the symbolic graph.</small></p><h2>Identity inventory</h2><pre id="instances"></pre><h2>Review findings</h2><pre id="findings"></pre></section>
<section><input id="search" placeholder="Search category, ID, attribute"><select id="scope"><option value="anchors">Canonical anchors</option><option value="all">All graph nodes</option></select><div id="nodes"></div><h2>Selected instance</h2><pre id="detail"></pre><h2>Directed relations</h2><pre id="edges"></pre><h2>Original detector hypotheses</h2><pre id="origins"></pre></section></main>
<script>const DATA=__DATA__;let row,nodes,selected=null,picture=new Image();const el=id=>document.getElementById(id);const canvas=el('canvas'),ctx=canvas.getContext('2d');
DATA.forEach((r,i)=>{let option=document.createElement('option');option.value=i;option.textContent=r.id;el('images').append(option)});
function box(n,color){let [x,y,x2,y2]=n.box;ctx.strokeStyle=color;ctx.lineWidth=3;ctx.strokeRect(x*canvas.width,y*canvas.height,(x2-x)*canvas.width,(y2-y)*canvas.height);ctx.fillStyle=color;ctx.font='15px sans-serif';ctx.fillText(n.id+': '+n.label,Math.max(2,x*canvas.width),Math.max(17,y*canvas.height-4))}
function paint(){ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(picture,0,0);if(selected){let targets=row.annotation.edges.filter(e=>e.source===selected.id).slice(0,8).map(e=>nodes[e.target]);targets.forEach(n=>box(n,'#e67e22'));box(selected,'#0084ff')}}
function choose(n){selected=n;el('detail').textContent=JSON.stringify({id:n.id,label:n.label,attributes:n.attributes,region_ids:n.region_ids,box:n.box},null,2);el('edges').textContent=row.annotation.edges.filter(e=>e.source===n.id||e.target===n.id).map(e=>`${e.source} (${nodes[e.source].label}) — ${e.predicate} → ${e.target} (${nodes[e.target].label})`).join('\\n');let regions=row.regions.filter(r=>n.region_ids.includes(r.id));el('origins').textContent=JSON.stringify(regions.map(r=>({id:r.id,box:r.box,hypotheses:r.origins})),null,2);paint()}
function list(){let query=el('search').value.toLowerCase();el('nodes').replaceChildren();row.annotation.nodes.filter(n=>(el('scope').value==='all'||n.id.startsWith('a_'))&&JSON.stringify(n).toLowerCase().includes(query)).forEach(n=>{let button=document.createElement('button');button.className='node';button.textContent=n.id+' · '+n.label;button.onclick=()=>choose(n);el('nodes').append(button)})}
function load(){row=DATA[Number(el('images').value)];nodes=Object.fromEntries(row.annotation.nodes.map(n=>[n.id,n]));selected=null;picture=new Image();picture.onload=()=>{canvas.width=picture.width;canvas.height=picture.height;paint()};picture.src=row.image;el('counts').textContent=`${row.regions.length} regions · ${row.annotation.nodes.length} nodes · ${row.annotation.edges.length} edges`;el('instances').textContent=row.instances.map(i=>`${i.canonical_id} (${nodes[i.canonical_id].label})\\nWhole-instance references: ${i.whole_node_ids.join(', ')}\\nParts: ${i.part_node_ids.join(', ')}`).join('\\n\\n');el('findings').textContent=row.findings.join('\\n\\n');el('detail').textContent='Choose a node. IDs distinguish instances even when category labels match.';el('edges').textContent='';el('origins').textContent='';list()}
el('images').onchange=load;el('search').oninput=list;el('scope').onchange=list;if(DATA.length)load();</script></body></html>'''
    path=output/'inspector.html';path.write_text(document.replace('__DATA__',data));return path


if __name__=='__main__':
    print(build_viewer())

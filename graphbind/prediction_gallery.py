from pathlib import Path
import base64
import io
import json
from PIL import Image


def write_prediction_gallery(path: Path, records: list[dict], title: str):
    data = []
    for record in records:
        with Image.open(record['image_path']) as image:
            image = image.convert('RGB')
            image.thumbnail((900, 700))
            stream = io.BytesIO()
            image.save(stream, format='JPEG', quality=88)
            encoded = 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode()
        data.append({**record, 'image_uri': encoded, 'width': image.width, 'height': image.height})
    payload = json.dumps(data).replace('<', '\\u003c')
    page = '''<!doctype html><meta charset="utf-8"><title>Image-to-graph predictions</title>
<style>body{font:15px system-ui;margin:24px;color:#24313c;background:#f5f6f8}h1{font-size:25px}button,select,input{padding:8px;margin:4px;border:1px solid #bdc8d0;border-radius:5px}main{display:grid;grid-template-columns:minmax(480px,1.1fr) minmax(360px,1fr);gap:20px}section{background:white;padding:18px;border-radius:8px}svg{width:100%;max-height:75vh}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:7px;border-bottom:1px solid #e2e6e9}tr{cursor:pointer}tr:hover{background:#e7f0ff}.scroll{max-height:35vh;overflow:auto}pre{white-space:pre-wrap}small{color:#526474}@media(max-width:900px){main{display:block}}</style>
<h1 id="title"></h1><p>Actual checkpoint outputs. Each node has its own identity. Coordinates below are external grounding diagnostics; they are not embedding features. Source annotations are partial.</p>
<select id="scene"></select><select id="view"><option value="graph">Predicted graph</option><option value="annotation">Partial source annotation</option></select><input id="filter" placeholder="Filter displayed nodes"><label><input type="checkbox" id="all"> Show all boxes</label><button id="download">Download complete record</button>
<p id="counts"></p><main><section><svg id="canvas"></svg><p id="selection">Select a node or edge to inspect its grounding.</p></section><section><h2>Nodes</h2><div class="scroll"><table><thead><tr><th>ID</th><th>Label</th><th>Attributes</th></tr></thead><tbody id="nodes"></tbody></table></div><h2>Directed edges</h2><div class="scroll"><table><thead><tr><th>Subject</th><th>Predicate</th><th>Object</th></tr></thead><tbody id="edges"></tbody></table></div><details><summary>Complete symbolic graph</summary><pre id="json"></pre></details></section></main>
<script>const data=PAYLOAD;document.getElementById('title').textContent=TITLE;
const $=id=>document.getElementById(id);const ns='http://www.w3.org/2000/svg';let selected=[];let edgeText='';
data.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=r.id;$('scene').append(o)});
function current(){return data[+$('scene').value]};function graph(){return current()[$('view').value]};
function box(n){return $('view').value==='annotation'?n.box:current().prediction_boxes[n.id]};
function draw(){let r=current(),g=graph(),s=$('canvas');s.replaceChildren();s.setAttribute('viewBox',`0 0 ${r.width} ${r.height}`);let im=document.createElementNS(ns,'image');im.setAttribute('href',r.image_uri);im.setAttribute('width',r.width);im.setAttribute('height',r.height);s.append(im);
g.nodes.forEach((n,i)=>{if(!$('all').checked&&!selected.includes(n.id))return;let b=box(n);if(!b)return;let rect=document.createElementNS(ns,'rect');for(let [k,v]of Object.entries({x:b[0]*r.width,y:b[1]*r.height,width:(b[2]-b[0])*r.width,height:(b[3]-b[1])*r.height,fill:'none',stroke:selected.includes(n.id)?'#e34238':`hsl(${i*47%360} 65% 45%)`,'stroke-width':selected.includes(n.id)?3:1.2}))rect.setAttribute(k,v);s.append(rect);rect.onclick=()=>{selected=[n.id];edgeText='';draw()};let label=document.createElementNS(ns,'text');label.setAttribute('x',b[0]*r.width+2);label.setAttribute('y',Math.max(14,b[1]*r.height+14));label.setAttribute('fill','#e34238');label.setAttribute('font-size',14);label.textContent=n.id+': '+n.label;s.append(label)});
if(selected.length===2){let a=g.nodes.find(n=>n.id===selected[0]),b=g.nodes.find(n=>n.id===selected[1]),x=box(a),y=box(b);if(x&&y){let line=document.createElementNS(ns,'line');line.setAttribute('x1',(x[0]+x[2])/2*r.width);line.setAttribute('y1',(x[1]+x[3])/2*r.height);line.setAttribute('x2',(y[0]+y[2])/2*r.width);line.setAttribute('y2',(y[1]+y[3])/2*r.height);line.setAttribute('stroke','#e34238');line.setAttribute('stroke-width',3);s.append(line)}}
$('selection').textContent=edgeText||g.nodes.filter(n=>selected.includes(n.id)).map(n=>n.id+': '+n.label+'; '+n.attributes.join(', ')).join(' → ')};
function render(){let r=current(),g=graph(),map=Object.fromEntries(g.nodes.map(n=>[n.id,n]));$('counts').textContent=`${g.nodes.length} nodes, ${g.edges.length} directed edges. Display filtering never changes the complete graph. Checkpoint epoch ${r.checkpoint_epoch}.`;$('nodes').replaceChildren();$('edges').replaceChildren();let q=$('filter').value.toLowerCase();g.nodes.filter(n=>(n.id+' '+n.label+' '+n.attributes.join(' ')).toLowerCase().includes(q)).forEach(n=>{let tr=document.createElement('tr');[n.id,n.label,n.attributes.join(', ')].forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});tr.onclick=()=>{selected=[n.id];edgeText='';draw()};$('nodes').append(tr)});
g.edges.forEach(e=>{let tr=document.createElement('tr');[e.source+': '+map[e.source].label,e.predicate,e.target+': '+map[e.target].label].forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});tr.onclick=()=>{selected=[e.source,e.target];edgeText=e.source+' '+map[e.source].label+' → '+e.predicate+' → '+e.target+' '+map[e.target].label;draw()};$('edges').append(tr)});$('json').textContent=JSON.stringify(g,null,2);draw()};
['scene','view'].forEach(k=>$(k).onchange=()=>{selected=[];edgeText='';render()});$('filter').oninput=render;$('all').onchange=draw;$('download').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(current(),null,2)],{type:'application/json'}));a.download=current().id.replace(':','_')+'.json';a.click();URL.revokeObjectURL(a.href)};render();</script>'''
    page = page.replace('PAYLOAD', payload).replace('TITLE', json.dumps(title).replace('<', '\\u003c'))
    path.write_text(page)

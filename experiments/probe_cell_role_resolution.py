"""Hold the role decoder and fitting families fixed while refining readable center anchors."""
from dataclasses import replace
import json
from pathlib import Path
import time

from PIL import Image
import torch

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.prepare_scoped_role_readout import LOCATION, REGIONS, padded_box
from experiments.probe_cell_role_decoder import DESTINATION as COARSE, load_panels, study
from graphbind.image_data import atomic_json
from graphbind.schema import Edge, Node, SceneGraph

DESTINATION = OUTPUT/'cell_role_resolution'
REGISTRY = SOURCE.parents[1]/'data/pretraining/external_v1/train.jsonl'
RESOLUTION = 6


def locations(row,raw):
    if raw['provenance']['image_sha256']!=row['provenance']['image_sha256']:
        raise ValueError(f'Box annotation has different source pixels for {row["id"]}')
    path = Path(row['registered_pixels']) if 'registered_pixels' in row else SOURCE/'pixels'/Path(row['image_path']).name
    with Image.open(path) as image:
        size = image.size
    decoded = SceneGraph.model_validate(raw['graph'])
    result = {}
    for node in decoded.nodes:
        if node.box is not None:
            x1,y1,x2,y2 = padded_box(node.box,size)
            x,y = (min(RESOLUTION-1,int(value*RESOLUTION)) for value in ((x1+x2)/2,(y1+y2)/2))
            result[node.id] = (node.label,x,y)
    return result


def relocate(blob,anchors):
    graph = SceneGraph.model_validate(blob).symbols_only()
    old_keys = {e.source for e in graph.edges if e.predicate==LOCATION}
    nodes = [n for n in graph.nodes if n.label not in REGIONS]
    edges = [e for e in graph.edges if e.predicate!=LOCATION]
    used = {}
    for node in list(nodes):
        # Refine exactly the existing location assertions so graph truth and scope stay fixed.
        if node.id not in old_keys:
            continue
        observed,x,y = anchors[node.id]
        if observed!=node.label:
            raise ValueError('Refined position does not name the original object instance')
        key = used.setdefault((x,y),f'__center_sixth_{x}_{y}')
        edges.append(Edge(source=node.id,predicate=LOCATION,target=key))
    nodes.extend(Node(id=key,label=f'image sixth row {y+1}, column {x+1}') for (x,y),key in used.items())
    return SceneGraph(nodes=nodes,edges=edges).model_dump()


def refine(panel,source):
    coords = {row['id']:locations(row,source[row['id']]) for row in panel.rows}
    graphs = [relocate(g,coords[r['id']]) for r,g in zip(panel.rows,panel.graphs,strict=True)]
    foils = {key:relocate(g,coords[key]) for key,g in panel.foils.items()}
    return replace(panel,graphs=graphs,foils=foils)


def registered_records(panels):
    needed = {row['id'] for panel in panels for row in panel.rows}
    raw = {}
    with REGISTRY.open() as source:
        for line in source:
            row = json.loads(line)
            if row['id'] in needed:
                if row['id'] in raw:
                    raise ValueError(f'Duplicate registered graph for {row["id"]}')
                raw[row['id']] = row
    if set(raw)!=needed:
        raise ValueError(f'Missing registered source locations for {sorted(needed-set(raw))[:10]}')
    return raw


def run():
    DESTINATION.mkdir(exist_ok=False)
    started = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    (train,held),_ = load_panels()
    raw = registered_records([train,*held])
    atomic_json(DESTINATION/'protocol.json',{'coarse_comparator':str(COARSE/'natural_result.json'),
        'scope':'Same frames, role edges, native targets, whole-family splits, model capacity and calibration search as '
                'the earlier natural cell field. Convert the existing center-third assertions to sixths using the '
                'registered source geometry. Decoder reads only named grid nodes and graph edges. Object extents, '
                'unquantized centers and the original boxes never enter the decoder.'})
    result = study(refine(train,raw),[refine(panel,raw) for panel in held],destination=DESTINATION)
    old_split = json.loads((COARSE/'natural_train_split.json').read_text())
    new_split = json.loads((DESTINATION/'natural_train_split.json').read_text())
    if old_split!=new_split:
        raise ValueError('Refinement changed one or more fitting or held families')
    result['seconds'] = time.monotonic()-started
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({k:{'fve':v['fve'],'contrasts':v['contrasts'],'actor_accuracy':v['role_accuracy']}
                      for k,v in result['panels'].items()},indent=2))

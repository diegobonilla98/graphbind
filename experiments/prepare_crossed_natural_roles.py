"""Lock visually reviewable scenes with two disjoint interactions of the same type."""
from collections import Counter
from itertools import combinations
import json
from math import dist
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.prepare_scoped_role_readout import PEOPLE, ROLES, padded_box, priority, scoped_graph
from experiments.probe_scoped_role_readout import descriptors
from experiments.probe_tile_sample_scaling import previous_families
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.region_completion import box_iou
from graphbind.schema import SceneGraph


OUT = OUTPUT/'natural_crossed_roles'
FIT_PER_SOURCE_ROLE = 64
REVIEW_LIMIT_PER_STRATUM = 6
MAX_NEAR_GAP = .20
COLORS = ('#28ff9e','#66dfff','#ffc44c','#ff6183')


def center(box):
    x1,y1,x2,y2 = box
    return ((x1+x2)/2,(y1+y2)/2)


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def distance_gap(boxes):
    a,b,x,y = (center(box) for box in boxes)
    correct = dist(a,x)+dist(b,y)
    crossed = dist(a,y)+dist(b,x)
    return (crossed-correct)/max(crossed,correct,1e-9)


def photo_path(row):
    return SOURCE/'pixels'/Path(row['image_path']).name


def prior_families():
    families = previous_families()
    sources = ('difficult_visual_roles/protocol.json','contextual_role_replication/protocol.json',
               'tile_sample_scaling/protocol.json')
    for relative in sources:
        data = json.loads((OUTPUT/relative).read_text())
        for key in ('rows','transfer','review','reviewed'):
            families.update(r['source_group'] for r in data.get(key,[]))
    return families


def candidate_edges(row):
    graph = row['graph']
    by_id = {n['id']:n for n in graph['nodes']}
    edges = [e for e in graph['edges'] if e['predicate'] in ROLES and e.get('status')=='present'
             and by_id[e['source']]['label'] in PEOPLE]
    existing = {(e['source'],e['predicate'],e['target']) for e in graph['edges'] if e.get('status')!='absent'}
    eligible = []
    for first,second in combinations(edges,2):
        a,b,x,y = first['source'],second['source'],first['target'],second['target']
        role = first['predicate']
        if (role!=second['predicate'] or len({a,b,x,y})!=4 or by_id[a]['label']!=by_id[b]['label']
                or (a,role,y) in existing or (b,role,x) in existing):
            continue
        boxes = [by_id[k].get('box') for k in (a,b,x,y)]
        if (not all(boxes) or min(map(area,boxes))<.0005
                or box_iou(*boxes[:2])>.40 or box_iou(*boxes[2:])>.40):
            continue
        eligible.append({'keys':[a,b,x,y],'predicate':role,'boxes':boxes,
                         'labels':[by_id[k]['label'] for k in (a,b,x,y)]})
    return eligible


def swapped_graph(graph, entry):
    a,b,x,y = entry['keys']
    replacements = {(a,entry['predicate'],x):y,(b,entry['predicate'],y):x}
    found = set()
    edges = []
    for edge in graph.edges:
        key = edge.source,edge.predicate,edge.target
        if key in replacements:
            found.add(key)
            edge = edge.model_copy(update={'target':replacements[key]})
        edges.append(edge)
    if found!=set(replacements):
        raise ValueError('Source crossed-role graph does not contain both selected assertions')
    return SceneGraph(nodes=graph.nodes,edges=edges)


def eligible(rows, excluded):
    found = []
    for row in rows:
        if row['source_group'] in excluded:
            continue
        proposals = candidate_edges(row)
        if not proposals:
            continue
        path = photo_path(row)
        with Image.open(path) as image:
            size = image.size
        observed = scoped_graph(SceneGraph.model_validate(row['graph']),size)
        correct = canonical_graph_json(observed)
        for item in proposals:
            crossed = swapped_graph(observed,item)
            if canonical_graph_json(crossed)==correct:
                continue
            for scope in ('inventory','location','unbound_interaction'):
                if descriptors(observed,scope)!=descriptors(crossed,scope):
                    raise ValueError('Double swap affects the inventory, location or actor-blind control')
            positions = [padded_box(box,size) for box in item['boxes']]
            gap = distance_gap(positions)
            found.append(item | {'row':row | {'graph':observed.model_dump(),'registered_pixels':str(path)},
                                 'crossed_graph':crossed.model_dump(),'source':row['provenance']['dataset'],
                                 'near':abs(gap)<=MAX_NEAR_GAP,'distance_gap':gap,'padded_boxes':positions})
    return found


def review_sheets(cases,destination=OUT):
    width,height = 385,310
    font = ImageFont.truetype('DejaVuSans.ttf',14)
    for offset in range(0,len(cases),6):
        page = Image.new('RGB',(3*width,2*height),'#20242a')
        header = ImageDraw.Draw(page)
        for i,item in enumerate(cases[offset:offset+6]):
            row = item['row']
            x,y = i%3*width,i//3*height
            with Image.open(row['registered_pixels']) as photo:
                rgb = ImageOps.contain(photo.convert('RGB'),(width-12,height-48))
            draw = ImageDraw.Draw(rgb)
            for label,color,box in zip(('A','B','X','Y'),COLORS,item['boxes'],strict=True):
                coords = [round(v*rgb.size[j%2]) for j,v in enumerate(box)]
                draw.rectangle(coords,outline=color,width=2)
                left,top = min(coords[0],rgb.width-23),max(0,coords[1]-16)
                draw.rectangle((left,top,left+17,top+16),fill=color)
                draw.text((left+4,top),label,font=font,fill='black')
            page.paste(rgb,(x+6,y+43))
            header.text((x+6,y+4),f'{offset+i+1:02} {row["id"]} {item["predicate"]}',font=font,fill='white')
            header.text((x+6,y+23),'A→X, B→Y   '+', '.join(item['labels'][2:]),font=font,fill='white')
        path = destination/f'review_{offset//6+1:02}.jpg'
        page.save(path,quality=95)


def run():
    OUT.mkdir(exist_ok=False)
    selection = SOURCE/'selection.json'
    stored = json.loads(selection.read_text())['splits']
    reserved = {r['source_group'] for key in ('joint','dev','final') for r in stored[key]}
    excluded = prior_families()|reserved
    train = stored['train']
    choices = eligible(train,excluded)
    counts = Counter()
    seen, photos = set(),set()
    review = []
    available = Counter((c['source'],c['predicate'],c['near']) for c in choices)
    for item in sorted(choices,key=lambda c:(not c['near'],priority('crossed-role-review',c['row']['id']+repr(c['keys'])))):
        row = item['row']
        family,digest = row['source_group'],row['provenance']['image_sha256']
        stratum = item['source'],item['predicate'],item['near']
        if (family in seen or digest in photos or counts[stratum]>=REVIEW_LIMIT_PER_STRATUM):
            continue
        seen.add(family)
        photos.add(digest)
        counts[stratum] += 1
        review.append(item)
    fit = []
    fit_counts = Counter()
    for row in sorted(train,key=lambda r:priority('crossed-role-fit',r['id'])):
        family = row['source_group']
        digest = row['provenance']['image_sha256']
        if family in seen|reserved or digest in photos:
            continue
        source = row['provenance']['dataset']
        present = {e['predicate'] for e in row['graph']['edges'] if e['predicate'] in ROLES and e.get('status')=='present'}
        options = {(source,p) for p in present if fit_counts[source,p]<FIT_PER_SOURCE_ROLE}
        if not options:
            continue
        stratum = min(options,key=lambda k:(fit_counts[k],k))
        graph = SceneGraph.model_validate(row['graph'])
        by_id = {n.id:n for n in graph.nodes}
        observed = [e for e in graph.edges if e.predicate==stratum[1] and e.status=='present'
                    and by_id[e.source].label in PEOPLE and by_id[e.source].box and by_id[e.target].box]
        if not observed:
            continue
        path = photo_path(row)
        with Image.open(path) as image:
            size = image.size
        pairs = [[padded_box(by_id[k].box,size) for k in (e.source,e.target)] for e in observed]
        fit.append(row | {'graph':scoped_graph(graph,size).model_dump(),'registered_pixels':str(path),
                          'geometry_positive_pairs':pairs,'fit_role':stratum[1]})
        fit_counts[stratum] += 1
        seen.add(family)
        photos.add(digest)
        if len(fit)==4*FIT_PER_SOURCE_ROLE:
            break
    if len(fit)!=4*FIT_PER_SOURCE_ROLE or len(review)<16:
        raise ValueError(f'Sparse crossed-role data: {len(fit)} fitting families and {len(review)} review candidates')
    for r in fit+[c['row'] for c in review]:
        digest = r['provenance']['image_sha256']
        if image_sha256(Path(r['registered_pixels']))!=digest or not (SOURCE/'native_features'/f'{digest}.pt').is_file():
            raise ValueError(f'Unregistered photo or native cache missing for {r["id"]}')
    fmt = lambda ns:{'/'.join(map(str,k)):v for k,v in sorted(ns.items())}
    atomic_json(OUT/'protocol.json',{'scope':'Propose two source positives with the same predicate, same subject category, '
        'distinct actors and distinct items. The foil crosses their targets only. Confirm both asserted and both crossed '
        'relationships visually before model scores. Near means absolute difference in two assignment center-distance '
        'sums divided by the larger sum is at most 0.20. Hold the original image, every node, region, degree, and '
        'actor-blind view fixed. Randomization and family exclusions precede scoring. Review strata are diagnostic.',
        'selection_sha256':image_sha256(selection),'eligible_proposals':fmt(available),
        'review_counts':fmt(counts),'fit_counts':fmt(fit_counts),'excluded_families':len(excluded),
        'fit':fit,'review':review})
    review_sheets(review)


if __name__=='__main__':
    run()

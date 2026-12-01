"""Find additional same-image actor foils using explicit public holding annotations."""
from collections import Counter, defaultdict
from itertools import product
import json
from math import dist, hypot
from pathlib import Path
from zipfile import ZipFile

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from graphbind.image_data import atomic_json, image_sha256

OUT = OUTPUT/'vcoco_role_availability'
REGISTRY = SOURCE.parents[1]/'data/pretraining/external_v1'
REPO_REVISION = '489cc4db74f2f10ab4b134f67da3874afbf245ab'


def select_labels(path: Path) -> dict[int,list[dict]]:
    actions = json.loads(path.read_text())
    holding = next(v for v in actions if v['action_name']=='hold')
    ids,images,labels,roles = (holding[k] for k in ('ann_id','image_id','label','role_object_id'))
    n = len(ids)
    if roles[:n]!=ids or len(roles)!=2*n or holding['role_name']!=['agent','obj']:
        raise ValueError('V-COCO holding role index differs from its released contract')
    result = defaultdict(list)
    for i,p,l,o in zip(images,ids,labels,roles[n:],strict=True):
        result[i].append({'actor':p,'label':l,'item':o})
    return result


def source_boxes(path: Path, images: set[int], ann_ids: set[int]):
    selected, found, names = {},{},{}
    with ZipFile(path) as data:
        for split in ('train2014','val2014'):
            with data.open(f'annotations/instances_{split}.json') as stream:
                coco = json.load(stream)
            names.update({r['id']:r['name'] for r in coco['categories']})
            for row in coco['images']:
                if row['id'] in images:
                    if row['id'] in selected:
                        raise ValueError('COCO image spans multiple official instance files')
                    selected[row['id']] = row | {'archive_split':split}
            for row in coco['annotations']:
                if row['id'] in ann_ids:
                    if row['id'] in found:
                        raise ValueError('COCO annotation identity duplicated')
                    found[row['id']] = {k:row[k] for k in ('id','image_id','category_id','bbox','iscrowd')}
            del coco
    return selected,found,names


def center(box):
    x,y,w,h = box
    return x+w/2,y+h/2


def point_box_distance(point, box):
    x,y,w,h = box
    u,v = point
    return hypot(max(x-u,0,u-(x+w)),max(y-v,0,v-(y+h)))


def run():
    source = OUT/'vcoco_trainval.json'
    annotations = OUT/'annotations_trainval2014.zip'
    registry = REGISTRY/'families.json'
    prior = SOURCE/'selection.json'
    ledger = json.loads(registry.read_text())
    prior_data = json.loads(prior.read_text())
    excluded = {r['source_group'] for block in prior_data['splits'].values() for r in block}
    del prior_data
    labels = select_labels(source)
    nomination = {}
    counts = Counter()
    for i,rows in labels.items():
        pos = [(r['actor'],r['item']) for r in rows if r['label']==1 and r['item']>0]
        explicit_no = [r['actor'] for r in rows if r['label']==0]
        if not (pos and explicit_no):
            continue
        counts['explicit_positive_and_negative_vcoco_images'] += 1
        family = ledger.get(f'coco:{i}')
        if family is None or family['quarantined'] or family['split']!='train':
            continue
        counts['registered_train'] += 1
        if family['source_group'] in excluded:
            continue
        counts['outside_v26'] += 1
        nomination[i] = [(a,o,b) for (a,o),b in product(pos,explicit_no) if len({a,o,b})==3]
    filtered_ids = {a for rows in nomination.values() for case in rows for a in case}
    images,boxes,cats = source_boxes(annotations,set(nomination),filtered_ids)
    optional = {}
    with (REGISTRY/'train.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if (key:=row['provenance'].get('canonical_image','')).startswith('coco:'):
                i = int(key.split(':')[1])
                if i in nomination and row['provenance'].get('image_sha256'):
                    optional.setdefault(i,row)
    result = []
    for i,triples in nomination.items():
        if i not in images or i not in optional:
            continue
        existing = optional[i]
        meta = images[i]
        candidates = []
        for h,o,n in triples:
            if not {h,o,n}<=set(boxes):
                continue
            good,obj,bad = (boxes[k] for k in (h,o,n))
            if any(b['image_id']!=i for b in (good,obj,bad)):
                raise ValueError('A semantic role points to a different COCO image')
            if cats[good['category_id']]!='person' or cats[bad['category_id']]!='person' or cats[obj['category_id']]=='person':
                continue
            if any(b['iscrowd'] for b in (good,obj,bad)):
                continue
            g,item,b = (x['bbox'] for x in (good,obj,bad))
            if min(item[2:])<15 or min(g[2:]+b[2:])<25:
                continue
            width,height = meta['width'],meta['height']
            person_scale = (g[2]*g[3])/(b[2]*b[3])
            if not .5<=person_scale<=2:
                continue
            point = center(item)
            d1,d2 = (dist(center(box),point) for box in (g,b))
            a1,a2 = (point_box_distance(point,box) for box in (g,b))
            counts['valid_box_triples'] += 1
            if d2>1.10*max(d1,1.) or a2>a1+max(width,height)*.01:
                continue
            counts['geometry_matched_triples'] += 1
            candidates.append({'item_label':cats[obj['category_id']],'holder':good,'item':obj,'foil':bad,
                'holder_center_distance':d1,'foil_center_distance':d2,'holder_box_distance':a1,
                'foil_box_distance':a2,'actor_box_area_ratio':person_scale})
        if candidates:
            result.append({'image_id':i,'family':existing['source_group'],
                'registered_training_row':existing['id'],'registered_original_path':existing['image_path'],
                'registered_pixel_sha256':existing['provenance']['image_sha256'],
                'official_coco_file':meta['file_name'],'size':[meta['width'],meta['height']],
                'choices':candidates})
    atomic_json(OUT/'screen.json',{'sources':{str(p):image_sha256(p) for p in (source,annotations,registry,prior)},
        'vcoco_repo_revision':REPO_REVISION,'counts':dict(counts),'candidate_images':len(result),
        'candidate_families':len({r['family'] for r in result}),'candidates':result,
        'scope':'V-COCO TRAIN+VAL annotations only. This uses registered GraphBind training families outside '
                'v26, and excludes the project final split. Each foil has an explicit holding label of zero. '
                'Missing roles are never negative labels. Pose or visibility requires subsequent image review. '
                'A same-image person swap does not isolate a physical role intervention.'})


if __name__=='__main__':
    run()

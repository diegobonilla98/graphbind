"""Propose held and worn items from frozen vision using only registered positive examples."""
from collections import defaultdict
import json
from math import floor
from pathlib import Path
import time

from PIL import Image
import torch
from torch.nn.functional import avg_pool2d,normalize

from experiments.calibrate_relational_target import OUTPUT,SEED,SOURCE
from experiments.prepare_scoped_role_readout import interaction_edges,padded_box,priority
from experiments.probe_difficult_visual_roles import DESTINATION as CHALLENGE
from experiments.probe_predicted_role_boxes import (DESTINATION as PEOPLE,IOU,canonical_label,
                                                    choose_distinct)
from graphbind.image_data import atomic_json
from graphbind.region_completion import box_iou
from graphbind.relational_evaluation import family_interval,feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'visual_item_exemplars'
MAX_POSITIVES_PER_CLASS = 18
MIN_POSITIVES_PER_CLASS = 6
PROPOSAL_COUNTS = (4,8,16)
GRID = 12


def item_positives(held_families):
    ordered = sorted(json.loads((SOURCE/'selection.json').read_text())['splits']['train'],
                     key=lambda r:priority('item-exemplars',r['id']))
    examples = defaultdict(dict)
    for row in ordered:
        family = row['source_group']
        if family in held_families or row['provenance']['dataset'] not in ('gqa','psg'):
            continue
        graph = SceneGraph.model_validate(row['graph'])
        nodes = {n.id:n for n in graph.nodes}
        for edge in interaction_edges(graph):
            node = nodes[edge.target]
            label = canonical_label(node.label)
            support = examples[label]
            if label=='person' or node.box is None or len(support)>=MAX_POSITIVES_PER_CLASS:
                continue
            support.setdefault(family,(row,node.box))
    return {label:list(members.values()) for label,members in sorted(examples.items())
            if len(members)>=MIN_POSITIVES_PER_CLASS}


def patch_vectors(h):
    # Identical per-level normalization for the annotated training centre and every image-only query cell.
    channels = h.shape[-1]
    levels = h.reshape(h.shape[0],GRID,GRID,channels).permute(0,3,1,2).float()
    neighborhoods = avg_pool2d(levels,3,stride=1,padding=1,count_include_pad=False)
    centre = normalize(h.float(),dim=-1).transpose(0,1).flatten(1)
    nearby = normalize(neighborhoods.permute(0,2,3,1).reshape_as(h),dim=-1).transpose(0,1).flatten(1)
    return normalize(torch.cat((centre,nearby),dim=1),dim=1)


def position_at(box):
    left,top,right,bottom = box
    cx,cy = (left+right)/2,(top+bottom)/2
    x,y = min(GRID-1,floor(GRID*cx)),min(GRID-1,floor(GRID*cy))
    return y*GRID+x,(cx-(x+.5)/GRID,cy-(y+.5)/GRID,right-left,bottom-top)


def candidate_box(cell,geometry):
    dx,dy,w,h = geometry
    x,y = (cell%GRID+.5)/GRID+dx,(cell//GRID+.5)/GRID+dy
    return max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)


def fit_bank(positives):
    contract = NativeFeatureContract()
    by_photo = defaultdict(list)
    for label,members in positives.items():
        for row,box in members:
            by_photo[row['provenance']['image_sha256']].append((label,row,box))
    groups = defaultdict(list)
    for entries in by_photo.values():
        row = entries[0][1]
        path = SOURCE/'pixels'/Path(row['image_path']).name
        with Image.open(path) as image:
            geometry = image.size
        features = patch_vectors(feature_for(row,SOURCE,contract).levels)
        for label,row,box in entries:
            cell,delta = position_at(padded_box(box,geometry))
            groups[label].append({'id':row['id'],'family':row['source_group'],'cell':cell,
                                  'geometry':delta,'feature':features[cell].clone()})
    return groups


def score_bank(query,bank):
    labels = list(bank)
    vectors = torch.stack([r['feature'] for label in labels for r in bank[label]])
    all_cosines = query@vectors.T
    routes = {}
    offset = 0
    for label in labels:
        examples = bank[label]
        vectors = all_cosines[:,offset:offset+len(examples)]
        values,indices = vectors.topk(3,dim=1)
        geometry = torch.tensor([r['geometry'] for r in examples])
        expected = (torch.softmax(12*values,dim=1)[:,:,None]*geometry[indices]).sum(dim=1)
        # Average three positive exemplar similarities so a singleton noisy match cannot win by itself.
        routes[label] = [{'label':label,'score':float(score),'box':candidate_box(cell,box),'cell':cell}
                         for cell,(score,box) in enumerate(zip(values.mean(dim=1).tolist(),expected.tolist()))]
        offset += len(examples)
    return routes


def rank_proposals(routes):
    kept = []
    by_label = defaultdict(list)
    ordered = sorted([proposal for values in routes.values() for proposal in values],
                     key=lambda r:r['score'],reverse=True)
    for candidate in ordered:
        label = candidate['label']
        if any(box_iou(candidate['box'],box)>=.65 for box in by_label[label]):
            continue
        by_label[label].append(candidate['box'])
        kept.append(candidate)
        if len(kept)==max(PROPOSAL_COUNTS):
            break
    return kept


def summarize(rows):
    metrics = {}
    for count in PROPOSAL_COUNTS:
        records = [r['scoring'][str(count)] | {'family':r['family'],'total':1} for r in rows]
        metrics[str(count)] = {key:family_interval(records,key,'total',SEED,10000)
                               for key in records[0] if key not in {'family','total'}}
    return metrics


def run():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    review = json.loads((CHALLENGE/'visual_decisions.json').read_text())['reviews']
    protocol = json.loads((CHALLENGE/'protocol.json').read_text())
    cases = [r for r in protocol['candidates'] if review[r['id']]['decision']=='accepted']
    source = {r['id']:r for r in protocol['rows']}
    families = {source[r['id']]['source_group'] for r in protocol['candidates']}
    people = {r['id']:r for r in json.loads((PEOPLE/'result.json').read_text())['records']}
    started = time.monotonic()
    positives = item_positives(families)
    atomic_json(DESTINATION/'protocol.json',{'excluded_families':sorted(families),'minimum_family_support':MIN_POSITIVES_PER_CLASS,
        'maximum_family_support':MAX_POSITIVES_PER_CLASS,'maximum_scored_proposals':PROPOSAL_COUNTS,
        'train_ids':{label:[row['id'] for row,_ in entries] for label,entries in positives.items()},
        'scope':'One annotated positive item exemplar per family and class. Missing positives do not become negatives. '
                'Frozen four-level features supply the 12 by 12 output grid. Role text and item identity are not supplied '
                'to the proposal model. The ranked list is a candidate diagnostic with provisional duplicate suppression.'})
    bank = fit_bank(positives)
    contract = NativeFeatureContract()
    result_rows = []
    for case in cases:
        key = case['id']
        row = source[key]
        query = patch_vectors(feature_for(row,SOURCE,contract).levels)
        routes = score_bank(query,bank)
        ordered = rank_proposals(routes)
        people_proposals = [r for r in people[key].get('proposals',[]) if canonical_label(r['label'])=='person']
        target = canonical_label(case['labels'][1])
        correct_category = sorted(routes.get(target,[]),key=lambda r:r['score'],reverse=True)
        metrics = {}
        for count in PROPOSAL_COUNTS:
            top = ordered[:count]
            matching = [p for p in top if p['label']==target]
            metrics[str(count)] = {'item_label_recovered':int(bool(matching)),
                'item_iou_25':int(any(box_iou(p['box'],case['item_box'])>=.25 for p in matching)),
                'item_iou_40':int(any(box_iou(p['box'],case['item_box'])>=IOU for p in matching)),
                'all_distinct_instances_recovered':int(choose_distinct(people_proposals+top,case) is not None)}
        result_rows.append({'id':key,'family':row['source_group'],'benchmark_item':target,'proposals':ordered,
            'label_training_support':len(bank.get(target,[])),'scoring':metrics,
            'supplied_class_only_best_5_iou':max((box_iou(p['box'],case['item_box']) for p in correct_category[:5]),default=0)})
        atomic_json(DESTINATION/'progress.json',{'done':len(result_rows),'total':len(cases),'records':result_rows})
    result = {'cases':len(cases),'categories':len(bank),'positive_exemplars':sum(len(entries) for entries in bank.values()),
              'metrics':summarize(result_rows),'records':result_rows,'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps({k:v for k,v in run().items() if k!='records'},indent=2))

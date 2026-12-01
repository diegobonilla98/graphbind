"""Challenge the frozen actor-location readouts when proximity cannot settle the role."""
from collections import Counter
import json
from math import dist

import torch

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.prepare_scoped_role_readout import contact_sheets, interaction_edges, padded_box, priority
from experiments.probe_visual_role_grounding import (DESTINATION as PREVIOUS, REVIEW_DIRECTORIES, centre,
                                                     evaluate, photo_size)
from graphbind.image_data import atomic_json
from graphbind.region_completion import box_iou
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'difficult_visual_roles'
PER_SOURCE_AND_ROLE = 9
MAX_DISTANCE_RATIO = 1.10


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def challenge_pair(row, not_needed) -> dict | None:
    graph = SceneGraph.model_validate(row['graph'])
    by_id = {node.id:node for node in graph.nodes}
    asserted = {(e.source,e.predicate,e.target) for e in graph.edges if e.status!='absent'}
    edges = [e for e in interaction_edges(graph) if e.predicate not in not_needed
             and by_id[e.source].box and by_id[e.target].box]
    if not edges:
        return None
    size = photo_size(row)
    for edge in sorted(edges,key=lambda e:priority('hard-role-edge',repr((row['id'],e.source,e.target,e.predicate)))):
        actor,item = by_id[edge.source],by_id[edge.target]
        actor_area = area(actor.box)
        if not .012<=actor_area<=.65:
            continue
        actor_box,item_box = (padded_box(n.box,size) for n in (actor,item))
        d = dist(centre(actor_box),centre(item_box))
        if d<.055:
            continue
        alternatives = []
        for node in graph.nodes:
            if (node.id in {actor.id,item.id} or node.label!=actor.label or node.box is None
                    or (node.id,edge.predicate,item.id) in asserted or box_iou(actor.box,node.box)>=.60
                    or not .4<=area(node.box)/actor_area<=2.5):
                continue
            false_box = padded_box(node.box,size)
            ratio = dist(centre(item_box),centre(false_box))/d
            if ratio<=MAX_DISTANCE_RATIO:
                alternatives.append((abs(ratio-1.),node.id,ratio,false_box))
        if alternatives:
            _,foil,ratio,foil_box = min(alternatives)
            return {'id':row['id'],'predicate':edge.predicate,'labels':[actor.label,item.label,actor.label],
                    'boxes':[actor.box,item.box,by_id[foil].box],'subject_box':actor_box,'item_box':item_box,
                    'foil_box':foil_box,'foil_to_actor_item_distance':ratio,
                    'source':actor.id,'target':item.id,'wrong_source':foil}
    return None


def prepare():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    former = json.loads((PREVIOUS/'protocol.json').read_text())
    excluded = {r['family'] for k in ('train','reviewed') for r in former[k]}
    for panel in REVIEW_DIRECTORIES:
        history = json.loads((OUTPUT/panel/'protocol.json').read_text())['splits']
        excluded.update(r['source_group'] for k in ('transfer','review') for r in history[k])
    rows = json.loads((SOURCE/'selection.json').read_text())['splits']['train']
    strata = {(source,role) for source in ('psg','gqa') for role in ('wearing','holding')}
    counts = Counter()
    members, candidates = {},[]
    for row in sorted(rows,key=lambda r:priority('hard-role-family',r['id'])):
        family,source = row['source_group'],row['provenance']['dataset']
        if family in excluded:
            continue
        remaining = {role for dataset,role in strata if dataset==source and counts[source,role]<PER_SOURCE_AND_ROLE}
        if not remaining:
            continue
        pair = challenge_pair(row,{'holding','wearing'}-remaining)
        if pair is None:
            continue
        members[row['id']] = row
        candidates.append(pair)
        counts[source,pair['predicate']] += 1
        excluded.add(family)
        if len(candidates)==PER_SOURCE_AND_ROLE*len(strata):
            break
    if len(candidates)<24:
        raise ValueError(f'Only {len(candidates)} hard geometry cases qualified before visual review')
    protocol = {'rows':list(members.values()),'candidates':candidates,
                'counts':{f'{src}/{role}':n for (src,role),n in counts.items()},
                'maximum_foil_to_actor_item_distance':MAX_DISTANCE_RATIO,
                'scope':'New families relative to earlier endpoints and the frozen positive training set. A same-label '
                        'alternative must be at most 10% farther from the known item than the annotated actor. '
                        'The selected cohort is intentionally hard for proximity. Visual decisions come before scoring.'}
    atomic_json(DESTINATION/'protocol.json',protocol)
    contact_sheets(candidates,members,DESTINATION)
    return {k:v for k,v in protocol.items() if k not in ('rows','candidates')}


def run():
    if (DESTINATION/'result.json').exists():
        raise FileExistsError('Retain the previous challenge result')
    former = json.loads((PREVIOUS/'protocol.json').read_text())
    protocol = json.loads((DESTINATION/'protocol.json').read_text())
    reviewed = json.loads((DESTINATION/'visual_decisions.json').read_text())['reviews']
    if set(reviewed)!={r['id'] for r in protocol['candidates']}:
        raise ValueError('Every challenge candidate requires an independent visual decision')
    registry = {r['id']:r for r in json.loads((SOURCE/'selection.json').read_text())['splits']['train']}
    train = [row | {'row':registry[row['id']]} for row in former['train']]
    held = [pair | {'row':registry[pair['id']],'panel':'proximity_challenge'} for pair in protocol['candidates']
            if reviewed[pair['id']]['decision']=='accepted']
    if not held:
        raise ValueError('The challenge panel has no independently verified cases')
    for key in (lambda r:r['row']['source_group'],lambda r:r['row']['provenance']['image_sha256']):
        if len({key(r) for r in train+held})!=len(train)+len(held):
            raise ValueError('An evaluation photo or family is repeated in the fit and challenge set')
    for pair in held:
        pair['item_label'] = pair['labels'][1]
    result = {'fit_families':len(train),'reviewed_families':len(held),'views':evaluate(train,held),
              'scope':'Same frozen feature transforms, exact training families and TRAIN-selected hyperparameters '
                      'as the original visual-centre probe. All challenge candidates are new held families.'}
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(5)
    print(json.dumps({name:{k:v for k,v in view.items() if k!='records'}
                      for name,view in run()['views'].items()},indent=2))

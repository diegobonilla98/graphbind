"""Emit symbolic scoped graphs from image-only proposals and verify explicit actor foils."""
import json
import time

import torch

from experiments.calibrate_relational_target import OUTPUT,SEED,SOURCE
from experiments.probe_item_role_cascade import DESTINATION as ITEMS
from experiments.probe_native_role_choice import CHALLENGE,answer_log_probs
from experiments.probe_natural_inventory_count import load_indexed_checkpoint
from experiments.probe_predicted_role_boxes import (DESTINATION as PEOPLE,canonical_label,
                                                    choose_distinct)
from experiments.prepare_scoped_role_readout import LOCATION,REGIONS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval,feature_for
from graphbind.schema import Edge,Node,SceneGraph

DESTINATION = OUTPUT/'autonomous_role_graphs'
LETTERS = tuple('ABC')
AVAILABLE = ('holding','wearing','unclear')


def pair_prompt(person,item,offset):
    def box(row):
        return [round(x*1000) for x in row['box']]

    order = AVAILABLE[offset:]+AVAILABLE[:offset]
    statements = {'holding':'That person is holding this specific item.',
                  'wearing':'That person is wearing this specific item.',
                  'unclear':'Neither relation is clearly supported for that person and item.'}
    lines = [f'{letter}. {statements[action]}' for letter,action in zip(LETTERS,order)]
    return ('Use the image to examine one person and one object. Coordinates are [left, top, right, bottom] '
            'on a 0 to 1000 scale of the square image. '
            f'The person is at {box(person)}. The item, a {item["label"]}, is at {box(item)}. '
            'Choose the one visible relationship.\n'+'\n'.join(lines)+'\nAnswer with only A, B, or C.'),order


def measure_pair(model,record,person,item,answer_ids):
    merged = {label:[] for label in AVAILABLE}
    for offset in range(len(LETTERS)):
        prompt,order = pair_prompt(person,item,offset)
        log_probs = answer_log_probs(model,record,prompt,'spatial_parser',answer_ids)
        for relation,value in zip(order,log_probs.tolist()):
            merged[relation].append(value)
    scores = {label:sum(values)/len(values) for label,values in merged.items()}
    chosen = sorted(scores,key=scores.get,reverse=True)
    accepted = chosen[0] if chosen[0]!='unclear' and scores[chosen[0]]>scores[chosen[1]] else None
    return {'scores':scores,'accepted':accepted,'margin':scores[chosen[0]]-scores[chosen[1]]}


def graph_seed(proposals):
    nodes = [Node(id=f'n{i}',label=canonical_label(row['label'])) for i,row in enumerate(proposals)]
    anchors = [Node(id=f'fixed_region_{i}',label=name) for i,name in enumerate(REGIONS)]
    location = []
    for i,row in enumerate(proposals):
        x1,y1,x2,y2 = row['box']
        x,y = min(2,int(1.5*(x1+x2))),min(2,int(1.5*(y1+y2)))
        location.append(Edge(source=f'n{i}',target=anchors[3*y+x].id,predicate=LOCATION))
    used = {e.target for e in location}
    return nodes+[n for n in anchors if n.id in used],location


def preserve_proposals(people,items):
    earlier = set()
    result = []
    for row in people+items:
        label = canonical_label(row['label']).strip() or 'unknow'
        key = label,tuple(row['box'])
        if key not in earlier:
            earlier.add(key)
            result.append({'label':label,'box':row['box']})
    return result


@torch.inference_mode()
def run():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    person_archive = {r['id']:r for r in json.loads((PEOPLE/'result.json').read_text())['records']}
    item_archive = {r['id']:r for r in json.loads((ITEMS/'result.json').read_text())['records']}
    truth = json.loads((CHALLENGE/'visual_decisions.json').read_text())['reviews']
    manifest = json.loads((CHALLENGE/'protocol.json').read_text())
    cases = {r['id']:r for r in manifest['candidates'] if truth[r['id']]['decision']=='accepted'}
    rows = {r['id']:r for r in manifest['rows']}
    if not set(person_archive)==set(item_archive)==set(cases):
        raise ValueError('Detector and role records must refer to exactly the locked photo panel')
    model,checkpoint,_ = load_indexed_checkpoint(DESTINATION)
    tokenizer = model.controller.processor.tokenizer
    names = [tokenizer.encode(txt,add_special_tokens=False) for txt in LETTERS]
    if not all(len(ids)==1 for ids in names) or len({ids[0] for ids in names})!=len(LETTERS):
        raise ValueError('Dialog answers must be distinct native tokens')
    answer_ids = [ids[0] for ids in names]
    atomic_json(DESTINATION/'protocol.json',{'checkpoint':str(checkpoint),'families':[rows[k]['source_group'] for k in cases],
        'scope':'No per-case annotation, predicate, inventory, selected candidate pair, or boxes enter graph inference. '
                'It scores every person/item pair from the separate image-only proposal streams, choosing hold, wear or unclear. '
                'Exam matching of the named true and false actors follows graph construction. Boxes and scores stay in provenance.',
        'scope_relations':['holding','wearing',LOCATION]})
    records = []
    started = time.monotonic()
    for key,case in cases.items():
        row = rows[key]
        target = feature_for(row,SOURCE,model.contract)
        raw_people = [p for p in person_archive[key].get('proposals',[]) if canonical_label(p['label'])=='person']
        raw_items = [p for p in item_archive[key]['arms']['open_items']['proposals'] if canonical_label(p['label'])!='person']
        proposals = preserve_proposals(raw_people,raw_items)
        nodes,edges = graph_seed(proposals)
        people = [i for i,p in enumerate(proposals) if p['label']=='person']
        items = [i for i,p in enumerate(proposals) if p['label']!='person']
        pair_records = []
        for actor in people:
            for item in items:
                decision = measure_pair(model,target,proposals[actor],proposals[item],answer_ids)
                pair_records.append({'actor':actor,'item':item,**decision})
                if decision['accepted'] is not None:
                    edges.append(Edge(source=f'n{actor}',target=f'n{item}',predicate=decision['accepted']))
                if len(pair_records)%16==0:
                    atomic_json(DESTINATION/'state.json',{'case':key,'completed':len(records),'total':len(cases),
                        'pairs_scored':len(pair_records),'pairs_total':len(people)*len(items),'pair_records':pair_records})
        graph = SceneGraph(nodes=nodes,edges=edges)
        if SceneGraph.model_validate_json(graph.model_dump_json()).model_dump()!=graph.model_dump():
            raise ValueError('Prediction changed over a scene graph round trip')
        # These boxes and the expected role are read only after all graph edges have been decided.
        matched = choose_distinct(proposals,case)
        true_edge, false_edge = False,False
        if matched is not None:
            (actor,_),(foil,_),(item,_) = matched
            index = {(e.source,e.predicate,e.target) for e in graph.edges}
            true_edge = (f'n{actor}',case['predicate'],f'n{item}') in index
            false_edge = (f'n{foil}',case['predicate'],f'n{item}') in index
        # The separate oracle comparison provides known boxes and a visually verified positive and foil.
        fixed_item = {'box':case['item_box'],'label':case['labels'][1]}
        positive = measure_pair(model,target,{'box':case['subject_box']},fixed_item,answer_ids)
        foil = measure_pair(model,target,{'box':case['foil_box']},fixed_item,answer_ids)
        records.append({'id':key,'family':row['source_group'],'total':1,'positive_edge':int(true_edge),
                        'verified_foil_edge':int(false_edge),'all_boxes':int(matched is not None),
                        'has_inventory':int(bool(people and items)),'graph':graph.model_dump(),
                        'canonical_graph':canonical_graph_json(graph),'external_proposals':proposals,
                        'external_pair_scores':pair_records,'oracle':{'positive':positive,'foil':foil},
                        'oracle_positive':int(positive['accepted']==case['predicate']),
                        'oracle_foil':int(foil['accepted']==case['predicate'])})
        atomic_json(DESTINATION/'progress.json',{'done':len(records),'total':len(cases),'records':records})
    stats = {key:family_interval(records,key,'total',SEED,10000) for key in
             ('has_inventory','all_boxes','positive_edge','verified_foil_edge','oracle_positive','oracle_foil')}
    result = {'summary':stats,'records':records,'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    print(json.dumps(run()['summary'],indent=2))

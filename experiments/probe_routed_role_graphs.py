"""Use image-predicted class hypotheses to drive a second independent localization pass."""
from collections import defaultdict
import json
import time

import torch

from experiments.calibrate_relational_target import OUTPUT,SEED,SOURCE
from experiments.probe_autonomous_role_graphs import DESTINATION as AUTONOMOUS,preserve_proposals
from experiments.probe_competitive_role_graphs import LETTERS,infer_graph
from experiments.probe_item_role_cascade import locate,named_boxes,named_prompt,named_schema
from experiments.probe_native_role_choice import CHALLENGE
from experiments.probe_natural_inventory_count import load_indexed_checkpoint
from experiments.probe_predicted_role_boxes import canonical_label,choose_distinct
from experiments.probe_visual_item_exemplars import DESTINATION as EXEMPLARS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.region_completion import box_iou
from graphbind.relational_evaluation import family_interval,feature_for

DESTINATION = OUTPUT/'routed_role_graphs'
CLASS_BUDGET = 6
DUPLICATE_IOU = .75


def route_classes(proposals):
    return list(dict.fromkeys(canonical_label(p['label']) for p in proposals))[:CLASS_BUDGET]


def put_together(proposals,extra):
    people = [p for p in proposals if p['label']=='person']
    earlier = [p for p in proposals if p['label']!='person']
    prior = defaultdict(list)
    for row in earlier:
        prior[row['label']].append(row['box'])
    retained = []
    for row in extra:
        label = canonical_label(row['label'])
        if any(box_iou(row['box'],box)>=DUPLICATE_IOU for box in prior[label]):
            continue
        retained.append(row)
        prior[label].append(row['box'])
    return preserve_proposals(people,earlier+retained)


@torch.inference_mode()
def run():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    first = json.loads((AUTONOMOUS/'result.json').read_text())['records']
    exemplar = {r['id']:r['proposals'] for r in json.loads((EXEMPLARS/'result.json').read_text())['records']}
    panel = json.loads((CHALLENGE/'protocol.json').read_text())
    rows = {r['id']:r for r in panel['rows']}
    truth = {r['id']:r for r in panel['candidates']}
    model,checkpoint,_ = load_indexed_checkpoint(DESTINATION)
    controller = model.controller
    letters = [controller.processor.tokenizer.encode(letter,add_special_tokens=False) for letter in LETTERS]
    if not all(len(ids)==1 for ids in letters) or len({ids[0] for ids in letters})!=len(LETTERS):
        raise ValueError('Competitive actor choices need distinct single-token letters')
    answer_ids = [ids[0] for ids in letters]
    settings = {'checkpoint':str(checkpoint),'classes_per_image':CLASS_BUDGET,'duplicate_iou':DUPLICATE_IOU,
                'scope':'Use ranked image-only positive exemplars to choose class prompts. Retain raw localized boxes '
                        'for every class. Combine with open items and image-only people. Build the graph before looking '
                        'at the tested item, predicate, actor or foil. Existing open proposals win near-duplicate ties.'}
    atomic_json(DESTINATION/'protocol.json',settings)
    records = []
    started = time.monotonic()
    for original in first:
        key = original['id']
        row,case = rows[key],truth[key]
        target = feature_for(row,SOURCE,model.contract)
        labels = route_classes(exemplar[key])
        located = []
        for label in labels:
            def update(step):
                atomic_json(DESTINATION/'state.json',{'stage':'localization','case':key,'done':len(records),
                    'total':len(first),'class':label,'new_tokens':step['generated_tokens'],
                    'prefix':controller.last_generation.get('text')})
            call = locate(model,target,named_prompt(label),named_schema(),lambda text:named_boxes(text,label),update)
            located.append({'queried_class':label,**call})
        extra = [proposal for call in located for proposal in call['proposals']]
        proposals = put_together(original['external_proposals'],extra)
        def update_edges(decisions):
            atomic_json(DESTINATION/'state.json',{'stage':'relations','case':key,'done':len(records),
                'total':len(first),'item_decisions':decisions})
        graph,decisions = infer_graph(model,target,proposals,answer_ids,update_edges)
        matched = choose_distinct(proposals,case)
        true,foil = 0,0
        if matched is not None:
            (actor,_),(wrong,_),(item,_) = matched
            facts = {(e.source,e.predicate,e.target) for e in graph.edges}
            true = int((f'n{actor}',case['predicate'],f'n{item}') in facts)
            foil = int((f'n{wrong}',case['predicate'],f'n{item}') in facts)
        records.append({'id':key,'family':row['source_group'],'total':1,'joint_localized':int(matched is not None),
                        'recovered_positive':true,'accepted_verified_foil':foil,'routed_labels':labels,
                        'raw_location_queries':located,'external_proposals':proposals,'external_choices':decisions,
                        'graph':graph.model_dump(),'canonical_graph':canonical_graph_json(graph)})
        atomic_json(DESTINATION/'progress.json',{'done':len(records),'total':len(first),'records':records})
    summary = {name:family_interval(records,name,'total',SEED,10000) for name in (
        'joint_localized','recovered_positive','accepted_verified_foil')}
    result = settings | {'summary':summary,'records':records,'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    print(json.dumps(run()['summary'],indent=2))

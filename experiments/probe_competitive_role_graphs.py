"""Test competitive primary-actor selection from image-only proposals."""
import json
import string
import time

import torch

from experiments.calibrate_relational_target import OUTPUT,SEED,SOURCE
from experiments.probe_autonomous_role_graphs import DESTINATION as PRIOR,graph_seed,measure_pair
from experiments.probe_native_role_choice import CHALLENGE,answer_log_probs
from experiments.probe_natural_inventory_count import load_indexed_checkpoint
from experiments.probe_predicted_role_boxes import choose_distinct
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval,feature_for
from graphbind.schema import Edge,SceneGraph

DESTINATION = OUTPUT/'competitive_role_graphs'
LETTERS = tuple(string.ascii_uppercase)


def actor_prompt(people,item,order):
    def box(row):
        return [round(value*1000) for value in row['box']]

    options = [f'{LETTERS[i]}. Person with box {box(people[person])}' if person is not None
               else f'{LETTERS[i]}. No clearly supported person in this list' for i,person in enumerate(order)]
    return ('Use the square image. The marked item is '+item['label']+' at box '+str(box(item))+'. '
            'All boxes are integer [left, top, right, bottom] on a 0 to 1000 scale. '
            'Which listed person is visibly holding or wearing that specific item? '
            'If no option is visually supported, choose the no-supported-person option. '
            'Choose one best answer.\n'+'\n'.join(options)+'\nReturn just the capital option letter.')


def rank_actors(model,target,people,item,answer_ids):
    candidates = (*range(len(people)),None)
    if len(candidates)>len(answer_ids):
        return {'selected':None,'reason':'More actors than this option alphabet can represent'}
    results = {option:[] for option in candidates}
    for rotation in range(len(candidates)):
        order = candidates[rotation:]+candidates[:rotation]
        prompt = actor_prompt(people,item,order)
        values = answer_log_probs(model,target,prompt,'spatial_parser',answer_ids[:len(order)]).tolist()
        for option,value in zip(order,values):
            results[option].append(value)
    means = {option:sum(values)/len(values) for option,values in results.items()}
    order = sorted(candidates,key=means.get,reverse=True)
    best = order[0] if len(order)>1 and means[order[0]]>means[order[1]] else None
    return {'selected':best,'log_probabilities':[{'actor':option,'mean':means[option]}
                                                for option in candidates]}


def infer_graph(model,feature,proposals,answer_ids,progress):
    people_ids = [i for i,p in enumerate(proposals) if p['label']=='person']
    people = [proposals[i] for i in people_ids]
    nodes,edges = graph_seed(proposals)
    decisions = []
    for item,proposal in enumerate(proposals):
        if proposal['label']=='person' or not people:
            continue
        actor = rank_actors(model,feature,people,proposal,answer_ids)
        who = people_ids[actor['selected']] if actor['selected'] is not None else None
        action = None
        if who is not None:
            action = measure_pair(model,feature,proposals[who],proposal,answer_ids[:3])
            if action['accepted'] is not None:
                edges.append(Edge(source=f'n{who}',target=f'n{item}',predicate=action['accepted']))
        decisions.append({'item':item,'actor_index':who,'actor_choice':actor,'predicate_choice':action})
        progress(decisions)
    return SceneGraph(nodes=nodes,edges=edges),decisions


@torch.inference_mode()
def run():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    prior = json.loads((PRIOR/'result.json').read_text())['records']
    protocol = json.loads((CHALLENGE/'protocol.json').read_text())
    lookup = {r['id']:r for r in protocol['rows']}
    cases = {r['id']:r for r in protocol['candidates']}
    model,checkpoint,_ = load_indexed_checkpoint(DESTINATION)
    tokens = [model.controller.processor.tokenizer.encode(letter,add_special_tokens=False) for letter in LETTERS]
    if not all(len(x)==1 for x in tokens) or len({x[0] for x in tokens})!=len(LETTERS):
        raise ValueError('Every candidate letter must be a distinct native token')
    answer_ids = [x[0] for x in tokens]
    atomic_json(DESTINATION/'protocol.json',{'checkpoint':str(checkpoint),'case_ids':[r['id'] for r in prior],
        'scope':'For each detected item all detected people compete with an explicit no-supported-person option. '
                'Answer letters are fully rotated. The selected person receives an independent holding, wearing, or unclear '
                'query. This branch predicts one primary role per item in the same diagnostic scope. It does not make '
                'absence claims about additional people or test multi-actor events.'})
    records = []
    started = time.monotonic()
    for original in prior:
        key = original['id']
        row,case = lookup[key],cases[key]
        feature = feature_for(row,SOURCE,model.contract)
        proposals = original['external_proposals']
        def progress(decisions):
            atomic_json(DESTINATION/'state.json',{'stage':'item_choices','case':key,'completed_images':len(records),
                'total_images':len(prior),'items_scored':len(decisions),'choices':decisions})
        graph,decisions = infer_graph(model,feature,proposals,answer_ids,progress)
        binding = choose_distinct(proposals,case)
        true, false = 0,0
        if binding is not None:
            (actor,_),(foil,_),(item,_) = binding
            facts = {(e.source,e.predicate,e.target) for e in graph.edges}
            true = int((f'n{actor}',case['predicate'],f'n{item}') in facts)
            false = int((f'n{foil}',case['predicate'],f'n{item}') in facts)
        reviewed_item = {'box':case['item_box'],'label':case['labels'][1]}
        reviewed_people = [{'box':case[key]} for key in ('subject_box','foil_box')]
        oracle = rank_actors(model,feature,reviewed_people,reviewed_item,answer_ids)
        oracle_role = (measure_pair(model,feature,reviewed_people[oracle['selected']],reviewed_item,answer_ids[:3])
                       if oracle['selected'] is not None else None)
        records.append({'id':key,'family':row['source_group'],'total':1,'recovered_positive':true,
            'accepted_verified_foil':false,'joint_localized':int(binding is not None),'graph':graph.model_dump(),
            'canonical_graph':canonical_graph_json(graph),'selections':decisions,
            'oracle_actor':oracle,'oracle_role':oracle_role,
            'oracle_exact':int(oracle['selected']==0 and oracle_role['accepted']==case['predicate'])})
        atomic_json(DESTINATION/'progress.json',{'complete':len(records),'total':len(prior),'records':records})
    stats = {key:family_interval(records,key,'total',SEED,10000) for key in (
        'recovered_positive','accepted_verified_foil','joint_localized','oracle_exact')}
    result = {'summary':stats,'records':records,'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    print(json.dumps(run()['summary'],indent=2))

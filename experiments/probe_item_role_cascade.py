"""Separate item localization from person proposals and infer actor and predicate jointly."""
import json
import time

import torch

from experiments.calibrate_relational_target import OUTPUT,SEED,SOURCE
from experiments.probe_native_role_choice import CHALLENGE,answer_log_probs
from experiments.probe_natural_inventory_count import load_indexed_checkpoint
from experiments.probe_predicted_role_boxes import (DESTINATION as PREVIOUS,IOU,canonical_label,choose_distinct,
                                                    decode_boxes,proposal_schema)
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import GraphSampleError
from graphbind.region_completion import box_iou
from graphbind.relational_evaluation import family_interval,feature_for

DESTINATION = OUTPUT/'item_role_cascade'
ITEM_TOKEN_BUDGET = 512
OPTIONS = tuple('ABCDE')
ROLE_OPTIONS = (('first','holding'),('second','holding'),('first','wearing'),('second','wearing'),('none','none'))
ITEM_PROMPT = ('List visible objects being held or worn by a person in this image. Include clothing, handheld objects '
    'and sports equipment when clearly visible. Output only JSON with one key "objects", whose value is a list. '
    'Each object has a specific common English "label" and one "bbox_2d" array of four integers. '
    'Coordinates are left, top, right, bottom on a 0 to 1000 scale of the square image. '
    'Exclude people, crowds, body parts and the background. An empty list is allowed if there is no visible item. '
    'Do not repeat an instance.')


def named_prompt(label: str) -> str:
    return (f'Locate each visible instance of "{label}". Output only JSON with key "boxes" and a list of boxes. '
            'Each box is [left, top, right, bottom] with integer coordinates from 0 to 1000 for the square image. '
            'Return an empty list if no instance is visible. Do not describe or locate any other category.')


def named_schema():
    box = {'type':'array','minItems':4,'maxItems':4,'items':{'type':'integer'}}
    return {'type':'object','properties':{'boxes':{'type':'array','items':box}},
            'required':['boxes'],'additionalProperties':False}


def named_boxes(text: str,label: str):
    value = json.loads(text)
    if not isinstance(value,dict) or set(value)!={'boxes'} or not isinstance(value['boxes'],list):
        raise ValueError('Expected a complete boxes array')
    return decode_boxes(json.dumps({'objects':[{'label':label,'bbox_2d':coords} for coords in value['boxes']]}))


def joint_role_prompt(case: dict,offset: int,original_order: bool) -> tuple[str,tuple]:
    def coords(box):
        return [round(1000*v) for v in box]

    first,second = (case['subject_box'],case['foil_box']) if original_order else (case['foil_box'],case['subject_box'])
    order = ROLE_OPTIONS[offset:]+ROLE_OPTIONS[:offset]
    display = {'first':'first','second':'second','none':'none'} if original_order else {
               'first':'second','second':'first','none':'none'}
    answers = [f'{letter}. The {person} person is {role} the item.' if person!='none'
               else f'{letter}. Neither relationship is clearly visible.'
               for letter,(person,role) in zip(OPTIONS,((display[loc],role) for loc,role in order))]
    prompt = ('Look at the square image. All boxes use integer [left, top, right, bottom] coordinates from 0 to 1000. '
              f'The first person is at {coords(first)} and the second person is at {coords(second)}. '
              f'The specific {case["labels"][1]} is at {coords(case["item_box"])}. '
              'Which statement best describes that item?\n'+'\n'.join(answers)+
              '\nAnswer with one capital letter from A to E.')
    return prompt,order


def score_role(model,record,case,indices):
    runs = []
    mapped = {option:[] for option in ROLE_OPTIONS}
    # Every option occupies every answer letter once per box order. The predicate is hidden from the prompt.
    for permutation in range(len(OPTIONS)):
        for original in (True,False):
            prompt,order = joint_role_prompt(case,permutation,original)
            values = answer_log_probs(model,record,prompt,'spatial_parser',indices).cpu()
            runs.append({'candidate_order':order,'original_box_order':original,'log_probabilities':values.tolist(),
                         'answer_mass':float(values.exp().sum())})
            for position,option in enumerate(order):
                mapped[option].append(float(values[position]))
    scores = {option:sum(values)/len(values) for option,values in mapped.items()}
    ordered = sorted(scores,key=scores.get,reverse=True)
    truth = ('first',case['predicate'])
    score = scores[truth]
    return {'correct':float(ordered[0]==truth and scores[ordered[0]]>scores[ordered[1]]),
            'highest_scoring':ordered[0],'truth_margin':score-max(v for key,v in scores.items() if key!=truth),
            'scoring_runs':runs}


def locate(model,feature,prompt,schema,reader,progress):
    controller = model.controller
    controller.progress_callback = progress
    latents = controller.retask(feature.parser_latents('spatial'),prompt)
    try:
        with model.adapter(None):
            raw,tokens = controller.generate_text(latents,token_budget=ITEM_TOKEN_BUDGET,chunk_tokens=ITEM_TOKEN_BUDGET,
                                                  output_schema=schema)
        proposals = reader(raw)
    except (GraphSampleError,TypeError,ValueError) as error:
        return {'complete':False,'raw':controller.last_generation.get('text'),'error':str(error),'proposals':[]}
    return {'complete':True,'raw':raw,'proposals':proposals,'generated_tokens':len(tokens)}


@torch.inference_mode()
def run():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    baseline = json.loads((PREVIOUS/'result.json').read_text())
    prior = {r['id']:r for r in baseline['records']}
    truth = json.loads((CHALLENGE/'visual_decisions.json').read_text())['reviews']
    manifest = json.loads((CHALLENGE/'protocol.json').read_text())
    cases = [r for r in manifest['candidates'] if truth[r['id']]['decision']=='accepted']
    rows = {r['id']:r for r in manifest['rows']}
    if {r['id'] for r in cases}!=set(prior):
        raise ValueError('The item-only comparison requires the same locked localization panel')
    model,checkpoint,_ = load_indexed_checkpoint(DESTINATION)
    controller = model.controller
    tokenizer = controller.processor.tokenizer
    options = [tokenizer.encode(letter,add_special_tokens=False) for letter in OPTIONS]
    if not all(len(option)==1 for option in options) or len({option[0] for option in options})!=len(OPTIONS):
        raise ValueError('Joint role answers must be distinct single native tokens')
    indices = [option[0] for option in options]
    payload = {'case_ids':[r['id'] for r in cases],'checkpoint':str(checkpoint),
               'item_prompt':ITEM_PROMPT,'named_prompt_template':named_prompt('<category>'),
               'item_token_budget':ITEM_TOKEN_BUDGET,'matching_iou':IOU,
               'scope':'Item-only open-name localization uses only the image and a fixed scope. The named arm '
                       'supplies the source item category as a diagnostic. Both reuse archived image-only people. '
                       'Labels and reference boxes align predictions for evaluation only. Joint choice infers both actor '
                       'and predicate over matched boxes and retains a neither choice. Gold boxes are a separate control.'}
    atomic_json(DESTINATION/'protocol.json',payload)
    records = []
    started = time.monotonic()
    features = {case['id']:feature_for(rows[case['id']],SOURCE,model.contract) for case in cases}
    for index,case in enumerate(cases):
        key = case['id']
        record = features[key]
        other = next(c['id'] for c in cases[index+1:]+cases[:index] if c['labels'][1]!=case['labels'][1])
        people = [p for p in prior[key].get('proposals',[]) if canonical_label(p['label'])=='person']
        results = {'gold_box_choice':score_role(model,record,case,indices),
                   'gold_wrong_image_choice':score_role(model,features[other],case,indices)}
        label = case['labels'][1]
        branches = [('open_items',ITEM_PROMPT,proposal_schema(),decode_boxes),
                    ('named_item',named_prompt(label),named_schema(),lambda raw:named_boxes(raw,label))]
        for arm,prompt,schema,reader in branches:
            def progress(state):
                atomic_json(DESTINATION/'state.json',{'case':key,'arm':arm,'completed':len(records),'total':len(cases),
                    'new_tokens':state['generated_tokens'],'prefix':controller.last_generation.get('text')})
            localization = locate(model,record,prompt,schema,reader,progress)
            items = localization['proposals']
            item_iou = max((box_iou(p['box'],case['item_box']) for p in items
                            if canonical_label(p['label'])==canonical_label(label)),default=0.)
            proposals = people+items
            matched = choose_distinct(proposals,case)
            localization |= {'item_iou':item_iou,'item_localized':int(item_iou>=IOU),
                             'all_instances_matched':int(matched is not None),'correct':0.}
            if matched:
                (ref,_),(alt,_),(obj,_) = matched
                new = case | {'subject_box':proposals[ref]['box'],'foil_box':proposals[alt]['box'],
                              'item_box':proposals[obj]['box'],'labels':['person',proposals[obj]['label']]}
                localization |= score_role(model,record,new,indices)
            results[arm] = localization
        records.append({'id':key,'family':rows[key]['source_group'],'wrong_image_id':other,'total':1,'arms':results})
        atomic_json(DESTINATION/'progress.json',{'counts':len(records),'total':len(cases),'records':records})
    summary = {}
    for arm in records[0]['arms']:
        result = [r['arms'][arm]|{'family':r['family'],'total':1} for r in records]
        summary[arm] = {metric:family_interval(result,metric,'total',SEED,10000)
                        for metric in ('complete','item_localized','all_instances_matched','correct') if metric in result[0]}
    outcome = payload | {'summary':summary,'records':records,'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',outcome)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return outcome


if __name__=='__main__':
    print(json.dumps(run()['summary'],indent=2))

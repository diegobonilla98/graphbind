"""Replace supplied actor-choice boxes with image-only proposals on the locked hard panel."""
import json
import time

import torch

from experiments.calibrate_relational_target import OUTPUT,SEED,SOURCE
from experiments.probe_native_role_choice import CHALLENGE,choice_scores,role_prompt
from experiments.probe_natural_inventory_count import load_indexed_checkpoint
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import GraphSampleError
from graphbind.region_completion import box_iou
from graphbind.relational_evaluation import family_interval,feature_for

DESTINATION = OUTPUT/'predicted_role_boxes'
TOKEN_LIMIT = 768
IOU = .40
PROPOSAL_PROMPT = ('Locate the visible people and the visible physical objects they hold or wear. '
    'Include people even when they are not holding anything. Use specific common English names for objects. '
    'For each clearly distinguishable physical instance emit its own box. Coordinates are integer left, top, right, bottom '
    'on a 0 to 1000 scale for this square image. Return only compact JSON '
    '{"objects":[{"label":"person","bbox_2d":[160,150,480,800]}]}. '
    'Do not output activities, roles, background regions, component parts of a person, multiple boxes for the same object, '
    'confidence, or any explanatory text.')


def canonical_label(label):
    label = label.strip().lower().replace('-',' ')
    if label in {'person','man','woman','boy','girl','child','skier','player','skateboarder','surfer','adult'}:
        return 'person'
    return {'watch':'wristwatch','clock':'wristwatch','baseball mitt':'baseball glove',
            'wii remote':'wii controller','ski':'skis','tennis racquet':'tennis racket'}.get(label,label)


def decode_boxes(text):
    payload = json.loads(text)
    if not isinstance(payload,dict) or set(payload)!={'objects'} or not isinstance(payload['objects'],list):
        raise ValueError('Expected one complete objects array')
    proposals = []
    for row in payload['objects']:
        if set(row)!={'label','bbox_2d'} or not isinstance(row['label'],str) or not row['label'].strip():
            raise ValueError('Each localized object requires a label and a box')
        values = row['bbox_2d']
        if not isinstance(values,list) or len(values)!=4 or any(type(x) is not int or not 0<=x<=1000 for x in values):
            raise ValueError('A proposal box is outside the declared integer coordinate space')
        x1,y1,x2,y2 = [x/1000 for x in values]
        if not (x1<x2 and y1<y2):
            raise ValueError('A proposal has nonpositive area')
        proposals.append({'label':row['label'],'box':(x1,y1,x2,y2)})
    return proposals


def choose_distinct(proposals, case):
    """Select named test instances by class and IoU after detecting every proposal."""
    def candidates(target,label):
        label = canonical_label(label)
        return [(i,box_iou(p['box'],target)) for i,p in enumerate(proposals) if canonical_label(p['label'])==label]

    actors = candidates(case['subject_box'],'person')
    foils = candidates(case['foil_box'],'person')
    objects = candidates(case['item_box'],case['labels'][1])
    combinations = [(a,f,o) for a in actors for f in foils for o in objects
                    if len({a[0],f[0],o[0]})==3 and min(a[1],f[1],o[1])>=IOU]
    if not combinations:
        return None
    return max(combinations,key=lambda trio:sum(value for _,value in trio))


def proposal_schema():
    row = {'type':'object','properties':{'label':{'type':'string','minLength':1,'maxLength':45},
            'bbox_2d':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'integer'}}},
            'required':['label','bbox_2d'],'additionalProperties':False}
    return {'type':'object','properties':{'objects':{'type':'array','items':row}},
            'required':['objects'],'additionalProperties':False}


@torch.inference_mode()
def run():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    decisions = json.loads((CHALLENGE/'visual_decisions.json').read_text())['reviews']
    manifest = json.loads((CHALLENGE/'protocol.json').read_text())
    cases = [r for r in manifest['candidates'] if decisions[r['id']]['decision']=='accepted']
    by_id = {row['id']:row for row in manifest['rows']}
    model,checkpoint,_ = load_indexed_checkpoint(DESTINATION)
    controller = model.controller
    tokenizer = controller.processor.tokenizer
    options = [tokenizer.encode(text,add_special_tokens=False) for text in ('A','B')]
    if not all(len(v)==1 for v in options):
        raise ValueError('A/B choices must have a single native token each')
    indices = [v[0] for v in options]
    atomic_json(DESTINATION/'protocol.json',{'case_ids':[r['id'] for r in cases],'checkpoint':str(checkpoint),
        'proposal_prompt':PROPOSAL_PROMPT,'proposal_minimum_iou':IOU,'token_allowance':TOKEN_LIMIT,
        'scope':'Only the frozen native image package enters the detector. Source annotations match its emitted boxes '
                'to the named benchmark instances after detection. The known relation is queried with predicted boxes. '
                'This selected-pair cascade does not fully generate the graph or test natural relation precision.'})
    records = []
    started = time.monotonic()
    for case in cases:
        key = case['id']
        row = by_id[key]
        feature = feature_for(row,SOURCE,model.contract)
        def progress(step):
            atomic_json(DESTINATION/'state.json',{'case':key,'completed':len(records),'total':len(cases),
                'generated_tokens':step['generated_tokens'],'prefix':controller.last_generation.get('text')})
        controller.progress_callback = progress
        base = {'id':key,'family':row['source_group'],'total':1,'complete':0,'all_instances_matched':0,'correct':0.}
        try:
            visual = controller.retask(feature.parser_latents('spatial'),PROPOSAL_PROMPT)
            with model.adapter(None):
                text,tokens = controller.generate_text(visual,token_budget=TOKEN_LIMIT,chunk_tokens=TOKEN_LIMIT,
                                                       output_schema=proposal_schema())
            proposals = decode_boxes(text)
        except (GraphSampleError,ValueError,TypeError) as error:
            base |= {'error':str(error),'raw':controller.last_generation.get('text')}
        else:
            base |= {'complete':1,'raw':text,'proposals':proposals,'generated_tokens':len(tokens)}
            matched = choose_distinct(proposals,case)
            if matched:
                (source,_),(foil,_),(item,_) = matched
                known = case | {'subject_box':proposals[source]['box'],'foil_box':proposals[foil]['box'],
                                'item_box':proposals[item]['box'],'labels':['person',proposals[item]['label'],'person']}
                choices = [choice_scores(model,feature,role_prompt(known,first),'spatial_parser',indices)
                           for first in (True,False)]
                margin = (choices[0]['log_odds_a_over_b']-choices[1]['log_odds_a_over_b'])/2
                base |= {'all_instances_matched':1,'matches':[{'index':index,'iou':iou} for index,iou in matched],
                          'choice_margin':margin,'choice_scores':choices,
                          'correct':.5 if abs(margin)<=1e-8 else float(margin>0)}
        records.append(base)
        atomic_json(DESTINATION/'progress.json',{'completed':len(records),'total':len(cases),'records':records})
    eligible = [row for row in records if row['all_instances_matched']]
    result = {'completion':family_interval(records,'complete','total',SEED,10000),
              'joint_box_coverage':family_interval(records,'all_instances_matched','total',SEED,10000),
              'choice_accuracy_on_matched':family_interval(eligible,'correct','total',SEED,10000),
              'choice_recovery_all_attempts':family_interval(records,'correct','total',SEED,10000),
              'records':records,'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    print(json.dumps({name:value for name,value in run().items() if name!='records'},indent=2))

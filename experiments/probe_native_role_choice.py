"""Ask frozen Qwen to bind a known item to one of two repeatedly swapped person references."""
import json
import time

import torch

from experiments.calibrate_relational_target import OUTPUT,SEED,SOURCE
from experiments.probe_difficult_visual_roles import DESTINATION as CHALLENGE
from experiments.probe_natural_inventory_count import load_indexed_checkpoint
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval,feature_for

DESTINATION = OUTPUT/'native_role_choice'


def role_prompt(case: dict, true_first: bool) -> str:
    def coordinates(box):
        return [round(1000*v) for v in box]

    a,b = (case['subject_box'],case['foil_box']) if true_first else (case['foil_box'],case['subject_box'])
    label,category = case['labels'][:2]
    relation = {'holding':'holds','wearing':'wears'}[case['predicate']]
    return ('Look at the square image. Coordinates are [left, top, right, bottom] on a 0 to 1000 scale. '
            f'The marked item is a {category}, bbox_2d={coordinates(case["item_box"])}. '
            f'There are two candidates of category {label}. A has bbox_2d={coordinates(a)}. '
            f'B has bbox_2d={coordinates(b)}. Which candidate {relation} that specific marked item? '
            'Answer with just the capital letter A or B.')


def answer_log_probs(model, record, prompt: str, adapter, indices: list[int]) -> torch.Tensor:
    controller = model.controller
    latents = controller.retask(record.parser_latents('spatial'),prompt)
    inputs = {name:value.to(controller.device) for name,value in latents.tensors.items()}
    with model.adapter(adapter),controller.cached_vision(latents):
        hidden = model.base.model(**inputs,pixel_values=torch.zeros(1,device=controller.device),
                                 past_key_values=None,use_cache=False,return_dict=True).last_hidden_state[0,-1]
        logits = model.base.lm_head(hidden).float()
    if controller.last_vision_cache_calls != 1:
        raise RuntimeError('Role choice did not consume the exact cached vision package once')
    return logits.log_softmax(-1)[indices]


def choice_scores(model, record, prompt: str, adapter, indices: list[int]) -> dict:
    log_probs = answer_log_probs(model,record,prompt,adapter,indices)
    return {'log_odds_a_over_b':float(log_probs[0]-log_probs[1]),
            'joint_answer_token_mass':float(log_probs.exp().sum()),'token_ids':indices}


@torch.inference_mode()
def run():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    decoded = json.loads((CHALLENGE/'visual_decisions.json').read_text())['reviews']
    manifest = json.loads((CHALLENGE/'protocol.json').read_text())
    pool = [r for r in manifest['candidates'] if decoded[r['id']]['decision']=='accepted']
    by_id = {row['id']:row for row in manifest['rows']}
    if len(pool)<8:
        raise ValueError('At least eight reviewed role cases are required for this diagnostic')
    model,checkpoint,_ = load_indexed_checkpoint(DESTINATION)
    tokenizer = model.controller.processor.tokenizer
    token_options = [tokenizer.encode(text,add_special_tokens=False) for text in ('A','B')]
    if not all(len(tokens)==1 for tokens in token_options) or token_options[0]==token_options[1]:
        raise ValueError('The two answer names must be distinct single native tokens')
    answer_indices = [tokens[0] for tokens in token_options]
    scope = {'checkpoint':str(checkpoint),'case_ids':[r['id'] for r in pool],
             'scope':'Conditional direction test on reviewed photos. The item and candidate person boxes are supplied '
                     'to the parser prompt. Score both option orders with the same frozen package and a wrong-image control. '
                     'This is not free-running graph generation or reconstruction.'}
    atomic_json(DESTINATION/'protocol.json',scope)
    started = time.monotonic()
    cached = {c['id']:feature_for(by_id[c['id']],SOURCE,model.contract) for c in pool}
    records = []
    for i,case in enumerate(pool):
        record = cached[case['id']]
        other = next(c for c in pool[i+1:]+pool[:i] if c['labels'][1]!=case['labels'][1]
                     and by_id[c['id']]['source_group']!=by_id[case['id']]['source_group'])
        wrong_image = cached[other['id']]
        views = {}
        for name,visual,adapter in (('base_correct_image',record,None),('base_wrong_image',wrong_image,None),
                                    ('adapter_correct_image',record,'spatial_parser'),
                                    ('adapter_wrong_image',wrong_image,'spatial_parser')):
            ordered = [choice_scores(model,visual,role_prompt(case,truth_first),adapter,answer_indices)
                       for truth_first in (True,False)]
            margin = (ordered[0]['log_odds_a_over_b']-ordered[1]['log_odds_a_over_b'])/2
            views[name] = {'margin':margin,'order_scores':ordered,'total':1,
                           'correct':.5 if abs(margin)<=1e-8 else float(margin>0)}
        records.append({'id':case['id'],'family':by_id[case['id']]['source_group'],'predicate':case['predicate'],
                        'wrong_image_id':other['id'],'views':views})
        atomic_json(DESTINATION/'progress.json',{'complete':len(records),'total':len(pool),'records':records})
    scores = {}
    for name in records[0]['views']:
        views = [record['views'][name]|{'family':record['family']} for record in records]
        scores[name] = {'accuracy':family_interval(views,'correct','total',SEED,10000),
                        'order_adjusted_log_odds':family_interval(views,'margin','total',SEED,10000),
                        'mean_answer_token_mass':sum(v['joint_answer_token_mass'] for row in views
                                                     for v in row['order_scores'])/(2*len(views))}
    for model_name in ('base','adapter'):
        paired = [{'family':r['family'],'total':1,
                   'gain':r['views'][f'{model_name}_correct_image']['correct']-r['views'][f'{model_name}_wrong_image']['correct']}
                  for r in records]
        scores[f'{model_name}_correct_minus_wrong'] = family_interval(paired,'gain','total',SEED,10000)
    result = scope | {'scoring':scores,'records':records,'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    print(json.dumps(run()['scoring'],indent=2))

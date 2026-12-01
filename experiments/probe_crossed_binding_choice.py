"""Check whether frozen Qwen can distinguish both pairings when the instances are supplied."""
import itertools
import json
from pathlib import Path

import torch

from experiments.calibrate_relational_target import SEED, SOURCE
from experiments.prepare_crossed_natural_roles import OUT
from experiments.prepare_hard_crossed_roles import OUT as HARD
from experiments.probe_contextual_role_target import final_prefill
from experiments.probe_crossed_natural_roles import locked
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract, extract_native_features


DESTINATION = OUT/'assisted_choice'


def prompt(case, reverse_people, reverse_items):
    boxes = [list(round(1000*v) for v in box) for box in case['padded_boxes']]
    people = list(zip(case['labels'][:2],boxes[:2],strict=True))
    items = list(zip(case['labels'][2:],boxes[2:],strict=True))
    if reverse_people:
        people.reverse()
    if reverse_items:
        items.reverse()
    (a,b),(x,y) = people,items
    predicate = {'holding':'holds','wearing':'wears'}[case['predicate']]
    text = ('Look at the square image. All boxes are [left,top,right,bottom] on a 0–1000 scale. '
        f'Person P is {a[0]} at {a[1]}. Person Q is {b[0]} at {b[1]}. '
        f'Object X is {x[0]} at {x[1]}. Object Y is {y[0]} at {y[1]}. '
        'Which assignment is visible? '
        f'A: P {predicate} X and Q {predicate} Y. B: P {predicate} Y and Q {predicate} X. '
        'Answer only with A or B.')
    return text, 1. if reverse_people==reverse_items else -1.


@torch.inference_mode()
def run():
    DESTINATION.mkdir(exist_ok=False)
    _,first,_ = locked()
    _,hard,_ = locked(HARD)
    cases = first+hard
    spec = NativeFeatureContract()
    options = json.loads(SETTINGS.read_text())
    qwen = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                        local_model_path=options['local_model_path'])
    tok = qwen.processor.tokenizer
    encoded = [tok.encode(letter,add_special_tokens=False) for letter in ('A','B')]
    if any(len(value)!=1 for value in encoded) or encoded[0]==encoded[1]:
        raise ValueError('Two distinct answer tokens are required')
    ids = [v[0] for v in encoded]
    pictures = {}
    for i,case in enumerate(cases):
        r = case['row']
        if i<len(first):
            pictures[r['id']] = feature_for(r,SOURCE,spec)
        else:
            native = extract_native_features(qwen,Path(r['registered_pixels']),spec)
            if native.image_sha256!=r['provenance']['image_sha256']:
                raise ValueError('Altered held photo in assisted choice')
            pictures[r['id']] = native

    def different_photo(case):
        compatible = [r for r in cases if r['predicate']==case['predicate']
                      and r['row']['source_group']!=case['row']['source_group']]
        def distance(other):
            return sum((u-v)**2 for a,b in zip(other['padded_boxes'],case['padded_boxes'],strict=True)
                       for u,v in zip(a,b,strict=True))
        return min(compatible,key=distance)['row']['id']

    other_images = {r['row']['id']:different_photo(r) for r in cases}
    atomic_json(DESTINATION/'protocol.json',{'replacement_ids':other_images,
        'inputs_sha256':{str(p):image_sha256(p) for p in (OUT/'visual_decisions.json',HARD/'visual_decisions.json')},
        'scope':'Two supplied people, two supplied items, and a predicate. Average both person and both item '
                'orders. The replacement photo comes from another participant family with the same predicate '
                'and the closest four supplied box coordinates. Prompts are identical across image conditions.'})
    records = []
    for i,case in enumerate(cases):
        row = case['row']
        fields = {}
        for mode,key in (('source',row['id']),('replacement',other_images[row['id']])):
            votes = []
            for flip_a,flip_b in itertools.product((False,True),repeat=2):
                query,sign = prompt(case,flip_a,flip_b)
                h = final_prefill(qwen,pictures[key],query).to(device=qwen.device,dtype=qwen.model.dtype)
                logprob = qwen.model.lm_head(h).float().log_softmax(0)[ids]
                votes.append({'signed_margin':sign*float(logprob[0]-logprob[1]),
                              'answer_mass':float(logprob.exp().sum())})
            margin = sum(v['signed_margin'] for v in votes)/len(votes)
            fields[mode] = {'margin':margin,'correct':.5 if abs(margin)<1e-9 else float(margin>0),'orders':votes}
        records.append({'family':row['source_group'],'id':row['id'],'predicate':case['predicate'],
                        'hard':i>=len(first),'total':1,'source_correct':fields['source']['correct'],
                        'replacement_correct':fields['replacement']['correct'],
                        'gain':fields['source']['correct']-fields['replacement']['correct'],'views':fields})
        atomic_json(DESTINATION/'progress.json',{'completed':len(records),'total':len(cases)})
    summary = {}
    for key,rows in [('initial',records[:len(first)]),('geometry_challenge',records[len(first):])]:
        summary[key] = {field:family_interval(rows,field,'total',SEED,10000)
                         for field in ('source_correct','replacement_correct','gain')}
    atomic_json(DESTINATION/'result.json',{'metrics':summary,'records':records})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

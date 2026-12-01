"""Measure image-dependent information about reviewed instance bindings before reconstruction."""
import argparse
from collections import Counter, defaultdict

import json
from pathlib import Path
import shutil
import time

import torch

from experiments.cache_nla_scene_context import INSTANCE, load_primary_latents
from experiments.probe_nla_instance_swaps import CACHE, SETTINGS, read
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract, configure_reset_prompt

LOCATION = 'located in fixed image region'


def facts(wire):
    g = json.loads(wire)
    node = {n['id']:n for n in g['nodes']}
    regions = defaultdict(list)
    for edge in g['edges']:
        if edge['predicate']==LOCATION:
            regions[edge['source']].append(node[edge['target']]['label'])
    names = {key:', '.join([n['label'],*n['attributes'],*sorted(regions[key])])
             for key,n in node.items()}
    return Counter((names[e['source']],e['predicate'],names[e['target']])
                   for e in g['edges'] if e['predicate']!=LOCATION)


def phrases(wires):
    a,b = facts(wires['graph']),facts(wires['foil'])
    correct,wrong = (sorted((a-b).elements()),sorted((b-a).elements()))
    if not correct or not wrong:
        return None
    if Counter(x[1] for x in correct)!=Counter(x[1] for x in wrong):
        raise ValueError('Visual probe candidates have different predicate counts')
    options = ('. '.join(f'A {x} {p} a {y}' for x,p,y in side)+'.' for side in (correct,wrong))
    categories = tuple((p,y.split(',')[0]) for _,p,y in correct)
    return (*options,categories)


def prompts(a,b):
    style = 'Which description better matches visible evidence in the image? Answer only A or B.'
    return [f'{style}\nA. {x}\nB. {y}' for x,y in ((a,b),(b,a))]


def margin(controller, visual, options, indices):
    scores = []
    for i,prompt in enumerate(options):
        cached = controller.retask(visual,prompt)
        data = {key:t.to(controller.device) for key,t in cached.tensors.items()}
        with controller.cached_vision(cached):
            x = controller.model.model(**data,pixel_values=torch.zeros(1,device=controller.device),
                                       use_cache=False,return_dict=True).last_hidden_state[0,-1]
        if controller.last_vision_cache_calls!=1:
            raise ValueError('Visual probe must pass exactly one native activation package')
        values = controller.model.lm_head(x)[indices].float()
        scores.append(float((-1 if i else 1)*(values[0]-values[1])))
    return {'mean':sum(scores)/2,'order_adjusted':scores}


def summarize(rows):
    result = {}
    for condition in ('image','wrong_image','zero'):
        scores = [r['scores'][condition]['mean'] for r in rows]
        result[condition] = [sum(x>0 for x in scores),sum(x==0 for x in scores),sum(x<0 for x in scores)]
    for baseline in ('wrong_image','zero'):
        gains = [{'family':r['family'],'count':1,
                  'gain':r['scores']['image']['mean']-r['scores'][baseline]['mean']} for r in rows]
        result[f'image_minus_{baseline}_nats'] = family_interval(gains,'gain','count',20261130,10000)
    return result


@torch.inference_mode()
def run(degree,out):
    start = time.monotonic()
    torch.set_num_threads(6)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    main = read(INSTANCE)['panel']
    other = read(degree/'protocol.json')
    blocks = {'reviewed_instances':[(r,r['wires']['fixed_node_wire']) for r in main],
              'degree_preserving':list(zip(other['records'],other['wires'],strict=True))}
    tests, aliases = {}, {}
    for panel,records in blocks.items():
        current = []
        aliases[panel] = []
        for record,wires in records:
            used = phrases(wires)
            if used is None:
                aliases[panel].append(record['id'])
                continue
            a,b,key = used
            current.append({'id':record['id'],'family':record['family'],'image_sha256':record['image_sha256'],
                            'options':prompts(a,b),'categories':key})
        for i,case in enumerate(current):
            pool = current[i+1:]+current[:i]
            ranking = lambda c: (c['categories']==case['categories'],
                                 {p for p,_ in c['categories']}=={p for p,_ in case['categories']})
            donor = max(pool,key=ranking)
            case['donor'] = donor['id']
            case['donor_matches_predicate_and_item'] = ranking(donor)[0]
        tests[panel] = current
    atomic_json(out/'protocol.json',{'images_and_prompts':tests,'unaddressable_visual_facts':aliases,
        'sources':{str(p):image_sha256(p) for p in (INSTANCE,degree/'protocol.json')},
        'scope':'Fixed pretrained base Qwen two-option visual diagnosis. Both orders. Compare exact registered '
                'visual activations, alternate image package with same relation and item when available, and '
                'zero visual activations. No boxes, learned parameters or external data. This is a capability '
                'control, not a reconstruction loss, since both alternatives are explicitly supplied.'})
    spec = NativeFeatureContract()
    model = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                          local_model_path=read(SETTINGS)['local_model_path'])
    configure_reset_prompt(model)
    tokenizer = model.processor.tokenizer
    ids = [tokenizer.encode(s,add_special_tokens=False) for s in ('A','B')]
    if any(len(x)!=1 for x in ids) or ids[0]==ids[1]:
        raise ValueError('Answer options must have distinct single-token targets')
    indices = [x[0] for x in ids]
    def fetch(row):
        return feature_for({'provenance':row},CACHE,spec)
    template = fetch(other['records'][0])
    packs = {}
    result = {}
    for panel,rows in tests.items():
        source = {r['id']:r for r,_ in blocks[panel]}
        latents = {r['id']:(load_primary_latents(source[r['id']],spec,template,packs)
                            if panel=='reviewed_instances' else fetch(r)).latents for r in rows}
        measured = []
        for i,r in enumerate(rows):
            actual = latents[r['id']]
            scores = {name:margin(model,x,r['options'],indices) for name,x in (
                ('image',actual),('wrong_image',latents[r['donor']]),('zero',actual.controlled('zero')))}
            measured.append(r | {'scores':scores})
            if (i+1)%10==0:
                print(panel,i+1,'/',len(rows),flush=True)
        atomic_json(out/f'{panel}_scores.json',measured)
        result[panel] = summarize(measured)
        print(panel,result[panel],flush=True)
    atomic_json(out/'summary.json',{'results':result,'seconds':time.monotonic()-start})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for n in ('degree','out'):
        p.add_argument(n,type=Path)
    run(**vars(p.parse_args()))

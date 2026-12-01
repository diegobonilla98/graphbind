"""Score opposing physical grips in the same phase and across balanced viewport translations."""
from collections import defaultdict
import json
from math import dist
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

from experiments.calibrate_relational_target import SEED
from experiments.prepare_phase_matched_handover import DESTINATION
from experiments.prepare_physical_handover import CROP_HEIGHT
from experiments.probe_contextual_role_target import final_prefill
from experiments.probe_physical_handover import RIDGE, grams, graph_for, normalized_gram, squared_distance, symbol_views
from experiments.probe_psg_spatial_factors import errors, graph_kernel, weights
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import family_interval
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import SceneGraph

ALIGNED_SIZE = (1600,826)
POSITION_SHIFT = 48
CONDITION = ('physical','crossed_crop')
QUESTION = ('Which person is visibly supporting the green plush toy in their hands? '
            'A: the person on the {first}. B: the person on the {second}. Answer A or B.')


def read_protocol():
    lock = json.loads((DESTINATION/'grip_lock.json').read_text())
    catalogs = [DESTINATION/'proposals.json',DESTINATION/'early_reach_review'/'proposals.json',
                DESTINATION/'supplementary_reach_review'/'proposals.json']
    choices = {r['id']:r for p in catalogs for r in json.loads(p.read_text())['proposals']}
    accepted = [choices[record['id']] | {'holders':record['holders'],'review':record['reason']}
                for record in lock['accepted']]
    if len({r['family'] for r in accepted})!=len(accepted) or len(accepted)<4:
        raise ValueError('Use at least four independent families, one match per participant pair')
    for r in accepted:
        if r['phase']!='before' or set(r['holders'])!={'left','right'} or len({v['camera'] for v in r['frames']})!=1:
            raise ValueError('Accepted photographs must share camera and temporal phase and show opposite holders')
    return lock | {'pairs':accepted}


def read_frame(point):
    cap = cv2.VideoCapture(point['video'])
    cap.set(cv2.CAP_PROP_POS_FRAMES,point['frame'])
    ok,bgr = cap.read()
    if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=point['frame']+1:
        raise ValueError(f'Cannot position to the approved frame in {point["video"]}')
    cap.release()
    return bgr[:CROP_HEIGHT,:,::-1].copy()


def matched_view(image, source, goal):
    width,height = image.shape[1],image.shape[0]
    out_w,out_h = ALIGNED_SIZE
    left = (width-out_w)//2 + round(source[0]-goal[0])
    top = (height-out_h)//2 + round(source[1]-goal[1])
    if not (0<=left<=width-out_w and 0<=top<=height-out_h):
        raise ValueError('Viewport balancing requires padding or a different fixed crop')
    return image[top:top+out_h,left:left+out_w],(left,top)


def make_rows(protocol, output):
    rows = []
    for pair in protocol['pairs']:
        points = sorted(zip(pair['holders'],pair['frames'],strict=True))
        mid_x,mid_y = (sum(v['center'][i] for _,v in points)/2 for i in (0,1))
        positions = [(mid_x-POSITION_SHIFT,mid_y),(mid_x+POSITION_SHIFT,mid_y)]
        base = {'family':pair['family'],'id':pair['id'],'phase':pair['phase'],'distance_px':pair['distance_px']}
        for holder,point in points:
            raw = read_frame(point)
            source = point['center']
            stages = [('physical','observed',raw,(0,0),source)]
            for label,goal in zip(('low','high'),positions,strict=True):
                array,origin = matched_view(raw,source,goal)
                destination_center = (goal[0]-(1920-ALIGNED_SIZE[0])//2,goal[1]-(CROP_HEIGHT-ALIGNED_SIZE[1])//2)
                actual = (source[0]-origin[0],source[1]-origin[1])
                if dist(actual,destination_center)>.72:
                    raise ValueError('Apparent item position failed the integer viewport alignment')
                stages.append(('crossed_crop',label,array,origin,destination_center))
            for condition,position,array,origin,center in stages:
                path = output/f'{pair["family"]}_{condition}_{position}_{holder}.png'
                Image.fromarray(array).save(path)
                height,width = array.shape[:2]
                cell = (int(12*center[0]/width),int(4*center[1]/height))
                graph = canonical_graph_json(graph_for('plushtoy',holder,cell))
                rows.append(base | {'holder':holder,'condition':condition,'position':position,'graph':graph,
                    'source_video':point['video'],'source_frame':point['frame'],'path':str(path),'sha256':image_sha256(path),
                    'crop_origin':origin,'display_item_center':center,'pixel_size':[width,height]})
    return rows


def color_controls(img,center):
    x,y = map(round,center)
    hue,saturation,value = cv2.split(cv2.cvtColor(img,cv2.COLOR_RGB2HSV))
    selected = (hue>=24)&(hue<=49)&(saturation>=34)&(value>=179)
    mask = np.zeros_like(selected)
    h,w = mask.shape
    mask[max(0,y-118):min(h,y+118),max(0,x-146):min(w,x+146)] = True
    toy = img*(selected&mask)[...,None]
    context = img.copy()
    context[max(0,y-140):min(h,y+240),max(0,x-390):min(w,x+390)] = 0
    def coarse(a):
        return torch.from_numpy(cv2.resize(a,(32,16),interpolation=cv2.INTER_AREA)).flatten().float()[None]/255.
    return {'coarse_rgb':coarse(img),'coarse_toy_only':coarse(toy),'coarse_outer_context':coarse(context)}


@torch.inference_mode()
def collect(rows, output):
    contract = NativeFeatureContract()
    settings = json.loads(SETTINGS.read_text())
    controller = LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                              local_model_path=settings['local_model_path'])
    ids = [controller.processor.tokenizer.encode(c,add_special_tokens=False) for c in ('A','B')]
    if any(len(tokens)!=1 for tokens in ids) or ids[0]==ids[1]:
        raise ValueError('Actor-choice answers must use distinct single native tokens')
    answer_ids = [p[0] for p in ids]
    targets, guesses = defaultdict(list),[]
    for i,row in enumerate(rows):
        path = Path(row['path'])
        if image_sha256(path)!=row['sha256']:
            raise ValueError(f'Input changed after selection: {path}')
        record = extract_native_features(controller,path,contract)
        context = final_prefill(controller,record)
        log_odds = []
        for first,second in (('left','right'),('right','left')):
            hidden = final_prefill(controller,record,QUESTION.format(first=first,second=second))
            logits = controller.model.lm_head(hidden.to(device=controller.device,dtype=controller.model.dtype)).float()
            a,b = logits[answer_ids]
            log_odds.append(float(b-a if first=='left' else a-b))
        odds = sum(log_odds)/2
        guesses.append(row | {'right_minus_left':odds,'logit_margins_by_option_order':log_odds,
                              'guess':'right' if odds>0 else 'left' if odds<0 else 'tie'})
        with Image.open(path) as rgb:
            views = color_controls(np.asarray(rgb),row['display_item_center'])
        views |= {'native_full':record.levels,'contextual_prefill':context[None],
                  'item_center':torch.tensor(row['display_item_center'],dtype=torch.float32)[None]}
        for name,value in views.items():
            targets[name].append(value)
        if i%8==0 or i+1==len(rows):
            atomic_json(output/'state.json',{'stage':'extracting','done':i+1,'total':len(rows)})
    return {k:torch.stack(v) for k,v in targets.items()},guesses


def ci(records, numerator, denominator='total'):
    return family_interval(records,numerator,denominator,SEED,10000)


def compare(rows,values):
    channels = grams(values)
    symbols = [symbol_views(SceneGraph.model_validate_json(row['graph'])) for row in rows]
    ranks, losses, shifts = [],[],[]
    for family in sorted({r['family'] for r in rows}):
        fit = torch.tensor([i for i,r in enumerate(rows) if r['family']!=family])
        held = torch.tensor([i for i,r in enumerate(rows) if r['family']==family])
        gram = normalized_gram(channels,fit)
        rmse = errors(torch.full((len(held),len(fit)),1/len(fit),dtype=torch.float64),gram,fit,held)
        test = range(len(fit),len(fit)+len(held))
        coef = {}
        for arm in ('location','actor_blind','bound'):
            kernel = graph_kernel([symbols[j][arm] for j in fit],[symbols[j][arm] for j in held])
            coef[arm] = weights(kernel,torch.arange(len(fit)),torch.tensor(test),RIDGE)
        view_errors = {arm:errors(c,gram,fit,held) for arm,c in coef.items()}
        for j in range(len(held)):
            losses.append({'family':family,'baseline':float(rmse[j]),'bound_error':float(view_errors['bound'][j]),
                           'vs_blind':float(view_errors['actor_blind'][j]-view_errors['bound'][j]),
                           'vs_location':float(view_errors['location'][j]-view_errors['bound'][j])})
        pos = [i for i in fit.tolist() if rows[i]['holder']=='right']
        neg = [i for i in fit.tolist() if rows[i]['holder']=='left']
        direction = gram[:,pos].mean(1)-gram[:,neg].mean(1)
        lookup = {(rows[j]['position'],rows[j]['holder']):i for i,j in enumerate(held.tolist())}
        tag = lambda i: int(held[i])
        positions = sorted({p for p,_ in lookup})
        for p in positions:
            a,b = (lookup[p,h] for h in ('left','right'))
            margin = float(direction[tag(b)]-direction[tag(a)])
            energy = squared_distance(gram,tag(a),tag(b))
            contrasts = {}
            for arm,w in coef.items():
                delta = w[b]-w[a]
                product = gram[fit,tag(b)]-gram[fit,tag(a)]
                contrasts[arm] = float((delta@gram[fit][:,fit]@delta)-2*delta@product+energy)
            ranks.append({'family':family,'position':p,'correct':.5 if margin==0 else float(margin>0),
                          'margin':margin,'total':1,'role_distance':energy,'difference_energy':energy,
                          'difference_vs_zero':energy-contrasts['bound'],
                          'difference_vs_blind':contrasts['actor_blind']-contrasts['bound']})
        if positions==['high','low']:
            for h in ('left','right'):
                a,b = (tag(lookup[p,h]) for p in positions)
                shifts.append({'family':family,'holder':h,'shift':squared_distance(gram,a,b),'total':1})
    out = {'orientation':ci(ranks,'correct'),'role_distance':ci(ranks,'role_distance'),
           'positive_difference_fve':ci(ranks,'difference_vs_zero','difference_energy'),
           'difference_vs_actor_blind':ci(ranks,'difference_vs_blind','difference_energy'),
           'absolute_bound_fve':1-sum(x['bound_error'] for x in losses)/sum(x['baseline'] for x in losses),
           'absolute_vs_actor_blind':ci(losses,'vs_blind','baseline'),'absolute_vs_location':ci(losses,'vs_location','baseline'),
           'ranks':ranks,'losses':losses}
    if shifts:
        out['same_holder_viewport_distance'] = ci(shifts,'shift')
    return out


def run():
    output = DESTINATION/'analysis'
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    lock = read_protocol()
    rows = make_rows(lock,output)
    atomic_json(output/'protocol.json',lock | {'rows':rows,'constant_shift_px':POSITION_SHIFT,
        'scope':'Physical RGB comparison on opposing holders in the same temporal phase. The crossed transform uses '
                'both holders at both apparent positions in the crop. Translation moves the entire scene; relative '
                'pose, object appearance and crop context can still reveal the role. Fitting leaves the whole pair out. '
                'Visual choices see fixed item/actor labels and original or crossed image pixels without boxes.'})
    values, guesses = collect(rows,output)
    torch.cuda.empty_cache()
    torch.save(values,output/'targets.pt')
    results = {}
    for condition in CONDITION:
        subset = [i for i,row in enumerate(rows) if row['condition']==condition]
        results[condition] = {name:compare([rows[i] for i in subset],target[subset]) for name,target in values.items()}
        choices = [guesses[i] | {'correct':float(guesses[i]['guess']==rows[i]['holder']),'total':1} for i in subset]
        results[condition]['native_image_only_choice'] = {'accuracy':ci(choices,'correct'),'choices':choices}
    result = {'pairs':len(lock['pairs']),'results':results,'seconds':time.monotonic()-started}
    atomic_json(output/'result.json',result)
    atomic_json(output/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({s:{k:v.get('orientation',v.get('accuracy')) for k,v in targets.items()}
        for s,targets in result['results'].items()},indent=2))

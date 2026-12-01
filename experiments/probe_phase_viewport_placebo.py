"""Measure the part of the crossed-crop handoff signal caused by viewport origin alone."""
from collections import defaultdict
import json
import time

from PIL import Image
import torch

from experiments.probe_phase_matched_handover import DESTINATION, ci, collect, read_frame
from experiments.probe_physical_handover import grams, normalized_gram
from graphbind.image_data import atomic_json, image_sha256


def crossed_origins(protocol, output):
    groups = defaultdict(dict)
    for row in protocol['rows']:
        if row['condition']=='crossed_crop':
            groups[row['family'],row['position']][row['holder']] = row
    points = {(point['video'],point['frame']):point for pair in protocol['pairs'] for point in pair['frames']}
    rows = []
    for (family,position),sides in sorted(groups.items()):
        for holder,other in (('left','right'),('right','left')):
            original = sides[holder]
            point = points[original['source_video'],original['source_frame']]
            source = read_frame(point)
            x,y = sides[other]['crop_origin']
            w,h = original['pixel_size']
            path = output/f'{family}_{position}_{holder}_at_{other}.png'
            Image.fromarray(source[y:y+h,x:x+w]).save(path)
            source_fields = {key:value for key,value in original.items() if key!='graph'}
            rows.append(source_fields | {'viewport_holder_tag':other,'crop_origin':[x,y],'path':str(path),
                'sha256':image_sha256(path),'display_item_center':[point['center'][0]-x,point['center'][1]-y]})
    return rows


def contrasts(rows):
    labels = {(r['family'],r['position'],r['holder'],r['viewport_holder_tag']):i for i,r in enumerate(rows)}
    keys = sorted({(r['family'],r['position']) for r in rows})
    diffs = torch.zeros((len(keys),3,len(rows)),dtype=torch.float64)
    for i,(family,position) in enumerate(keys):
        ll,lr,rl,rr = (labels[family,position,a,b] for a,b in (
            ('left','left'),('left','right'),('right','left'),('right','right')))
        diffs[i,0,[ll,rr]] = torch.tensor([-1.,1.],dtype=torch.float64)
        diffs[i,1,[ll,lr,rl,rr]] = torch.tensor([-.5,.5,-.5,.5],dtype=torch.float64)
        diffs[i,2,[ll,lr,rl,rr]] = torch.tensor([-.5,-.5,.5,.5],dtype=torch.float64)
    if not torch.equal(diffs[:,0],diffs[:,1]+diffs[:,2]):
        raise ValueError('The viewport and physical-source effects must sum exactly to the observed difference')
    return keys,diffs


def compare(rows,values):
    keys,diffs = contrasts(rows)
    channels = grams(values)
    records = []
    for i,(family,position) in enumerate(keys):
        keep = [j for j,row in enumerate(rows) if row['family']!=family and row['holder']==row['viewport_holder_tag']]
        gram = normalized_gram(channels,torch.tensor(keep))
        orientation = diffs[[f!=family for f,_ in keys],0].mean(0)
        row = {'family':family,'position':position,'total':1}
        for j,view in enumerate(('observed','viewport','physical_source')):
            change = diffs[i,j]
            magnitude = float(change@gram@change)
            projected = float(change@gram@orientation)
            row |= {f'{view}_power':magnitude,f'{view}_projection':projected,
                    f'{view}_correct':.5 if abs(projected)<=1e-12 else float(projected>0)}
        records.append(row)
    metrics = {key:ci(records,key) for key in records[0] if key not in ('family','position','total')}
    total = sum(row['observed_projection'] for row in records)
    if total>0:
        metrics['viewport_fraction_of_observed_projection'] = sum(row['viewport_projection'] for row in records)/total
    return {'metrics':metrics,'records':records}


def run():
    output = DESTINATION/'viewport_placebo'
    output.mkdir(exist_ok=False)
    source = DESTINATION/'analysis'
    protocol = json.loads((source/'protocol.json').read_text())
    held = crossed_origins(protocol,output)
    baseline_ids = [i for i,r in enumerate(protocol['rows']) if r['condition']=='crossed_crop']
    old = [protocol['rows'][i] | {'viewport_holder_tag':protocol['rows'][i]['holder']} for i in baseline_ids]
    atomic_json(output/'protocol.json',{'observed':old,'placebos':held,
        'scope':'For the same hand posture and pixels, also apply the crop origin used for the opposing source frame. '
                'Viewport tags are deliberately not true role labels. The paired source-state component keeps the '
                'viewport origin the same. Raw matching physical centroid differences and all other source-image '
                'cues can still contribute to that component.'})
    started = time.monotonic()
    extras, guesses = collect(held,output)
    torch.cuda.empty_cache()
    torch.save(extras,output/'targets.pt')
    baseline = torch.load(source/'targets.pt',map_location='cpu',weights_only=True)
    names = ('native_full','contextual_prefill','coarse_rgb','coarse_toy_only','coarse_outer_context','item_center')
    results = {key:compare(old+held,torch.cat((baseline[key][baseline_ids],extras[key]))) for key in names}
    original = json.loads((source/'result.json').read_text())['results']['crossed_crop']['native_image_only_choice']['choices']
    by_key = {(r['family'],r['position'],r['holder']):r for r in original}
    scores = []
    for row in guesses:
        prev = by_key[row['family'],row['position'],row['holder']]
        scores.append({'family':row['family'],'position':row['position'],'holder':row['holder'],'total':1,
                       'original_guess':prev['guess'],'placebo_guess':row['guess'],
                       'changed':float(row['guess']!=prev['guess']),'still_correct':float(row['guess']==row['holder'])})
    final = {'targets':results,'image_choice':{'changed':ci(scores,'changed'),'accuracy':ci(scores,'still_correct'),
        'scores':scores},'seconds':time.monotonic()-started}
    atomic_json(output/'result.json',final)
    atomic_json(output/'state.json',{'stage':'completed'})
    return final


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({name:r['metrics'] for name,r in result['targets'].items()},indent=2))

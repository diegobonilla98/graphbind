"""Replicate strict same-take graph reward on new Cornell participants."""
import json
from math import hypot
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from experiments.prepare_genoa_handover import frame_at
from experiments.prepare_scoped_role_readout import GRID, SITE
from experiments.prepare_sequential_held_replication import OUT
from experiments.probe_contextual_role_target import final_prefill, verify_pixels
from experiments.probe_genoa_handover import extract, graph_for
from experiments.probe_role_query_transfer import score_external
from experiments.probe_sequential_same_take import (
    MIN_DIRECTION_COS, OUT as DONOR, PRIMARY_LIMIT, QUERY_TARGET, QUESTION, cell, cosine, displacement, marked_center,
)
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_features import NativeFeatureContract, extract_native_features


CROP = (400,5,1420,625)
TILE = (252,153)
STRIDE = 174


def sheets(label='review', plan_name='windows.json'):
    parent = OUT/label
    parent.mkdir(exist_ok=False)
    plan_path = OUT/plan_name
    jobs = json.loads(plan_path.read_text())
    clips_path = OUT/'clip_provenance.json'
    clips = {r['participant_family']:r for r in json.loads(clips_path.read_text())['records'] if 'failure' not in r}
    records = []
    for family, requested in jobs.items():
        clip = clips[family]
        frames = sorted(set(requested))
        canvas = Image.new('RGB',(TILE[0]*6,STRIDE*((len(frames)+5)//6)),'#eee')
        draw = ImageDraw.Draw(canvas)
        mapped = []
        if image_sha256(Path(clip['path']))!=clip['sha256']:
            raise ValueError(f'Source bytes changed for {family}')
        for i,frame in enumerate(frames):
            x,y = i%6*TILE[0],i//6*STRIDE
            photo = Image.fromarray(frame_at(clip['path'],frame)).crop(CROP).resize(TILE)
            canvas.paste(photo,(x,y+18))
            draw.text((x+3,y+2),f'{family} frame {frame}',fill='black')
            mapped.append({'frame':frame,'origin':[x,y+18]})
        path = parent/f'{family}.jpg'
        canvas.save(path,quality=95)
        records.append({'family':family,'source':clip['path'],'source_sha256':clip['sha256'],'sheet':str(path),
                        'sheet_sha256':image_sha256(path),'proposals':mapped})
    atomic_json(parent/'protocol.json',{'windows_sha256':image_sha256(plan_path),
        'source_sha256':image_sha256(clips_path),'clips':records,'crop':CROP,'tile':TILE,
        'selection':'Review separated sole grips, with no contact ambiguity. Lock one geometry-selected triplet '
                    'per new participant. Use the prior strict limits and prefer eligible strict cases. '
                    'Also report broader roles with displacement magnitude within max(16px,25%). Primary '
                    'strict set keeps the exact same 12 by 4 location symbol, at most 96px role displacement '
                    'and temporally oriented cosine at least 0.70. Use only the frozen donor participants.'})


def pick_triplets(right, left):
    options = []
    for before in right:
        for after in left:
            if before['frame']>=after['frame']:
                continue
            role = displacement(before['center_px'],after['center_px'])
            distance = hypot(*role)
            holds = ((before,after,c,displacement(c['center_px'],before['center_px']))
                     for c in right if c['frame']<before['frame'])
            releases = ((after,before,c,displacement(after['center_px'],c['center_px']))
                        for c in left if c['frame']>after['frame'])
            for anchor,opposite,control,vector in (*holds,*releases):
                control_distance = hypot(*vector)
                difference = abs(distance-control_distance)
                if difference>max(16.,.25*distance):
                    continue
                direction = cosine(role,vector)
                same = before['graph_cell']==after['graph_cell']==control['graph_cell']
                strict = bool(same and distance<=PRIMARY_LIMIT and direction>=MIN_DIRECTION_COS)
                geometry = {'strict':strict,'role_distance_px':distance,'motion_distance_px':control_distance,
                            'distance_error_px':difference,'cosine':direction,'same_location':same,
                            'role_vector_px':role,'motion_vector_px':vector}
                pair = {'id':before['family'],'anchor':anchor,'opposite':opposite,'same':control,'geometry':geometry}
                rank = (not strict,not same,direction<MIN_DIRECTION_COS,distance,difference,
                        after['frame']-before['frame'],control['frame'],anchor['frame'],opposite['frame'])
                options.append((rank,pair))
    if not options:
        return None
    return min(options,key=lambda x:x[0])[1]


def lock_frames():
    directory = OUT/'review'
    protocol = directory/'protocol.json'
    marks_path = directory/'grip_marks.json'
    content = json.loads(protocol.read_text())
    fine_protocol = OUT/'fine_review/protocol.json'
    finer = {c['family']:c for c in json.loads(fine_protocol.read_text())['clips']} if fine_protocol.exists() else {}
    choices = json.loads(marks_path.read_text())
    if set(choices)!={r['family'] for r in content['clips']}:
        raise ValueError('Every zoomed clip requires a local visual grip review')
    frames = OUT/'frames'
    frames.mkdir(exist_ok=False)
    triplets, availability = [],[]
    for c in content['clips']:
        family = c['family']
        if image_sha256(Path(c['source']))!=c['source_sha256'] or image_sha256(Path(c['sheet']))!=c['sheet_sha256']:
            raise ValueError(f'Clip or review sheet changed for {family}')
        proposals = {p['frame']:p for p in c['proposals']}
        if family in finer:
            fine = finer[family]
            if fine['source_sha256']!=c['source_sha256'] or image_sha256(Path(fine['sheet']))!=fine['sheet_sha256']:
                raise ValueError(f'Fine review uses different source bytes for {family}')
            if set(proposals)&{p['frame'] for p in fine['proposals']}:
                raise ValueError(f'Fine and coarse crops have ambiguous duplicate frame numbers for {family}')
            proposals.update({p['frame']:p for p in fine['proposals']})
        reviewed = {}
        for holder in ('right','left'):
            reviewed[holder] = []
            for mark in choices[family][holder]:
                n,x,y = mark
                center = marked_center([x,y],proposals[n],crop=CROP,tile=TILE)
                location = cell(center,(1920,1080))
                reviewed[holder].append({'family':family,'position':'unshelving','holder':holder,
                                         'center_px':center,'graph_cell':location,'frame':n})
        pair = pick_triplets(reviewed['right'],reviewed['left'])
        availability.append({'family':family,'sole_grip_counts':{k:len(v) for k,v in reviewed.items()},
                             'selected':pair is not None,'strict':bool(pair and pair['geometry']['strict'])})
        if pair is None:
            continue
        for name in ('anchor','opposite','same'):
            frame = pair[name]
            rgb = frame_at(c['source'],frame['frame'])
            path = frames/f'{family}_{frame["frame"]}.png'
            Image.fromarray(rgb).save(path)
            with Image.open(path) as verified:
                if rgb.shape!=(1080,1920,3) or not np.array_equal(np.asarray(verified),rgb):
                    raise ValueError(f'Original RGB bytes were not preserved for {path}')
            graph = graph_for(frame['holder'],frame['graph_cell'],'cardboard box')
            frame.update(path=str(path),sha256=image_sha256(path),graph=canonical_graph_json(graph),
                         motion=name=='same',source_sha256=c['source_sha256'])
        triplets.append(pair)
    atomic_json(OUT/'scored_manifest.json',{'review_sha256':image_sha256(marks_path),
        'protocol_sha256':image_sha256(protocol),'comparisons':triplets,'availability':availability})
    return triplets


@torch.inference_mode()
def extract_held_targets(records, destination, question, query):
    native,choices,proofs = extract(records,destination/'feature_state.json',question)
    native['native_fixed_cell'] = native['native_full'][:,0:1,SITE[0]*GRID+SITE[1],:]
    spec = NativeFeatureContract()
    settings = json.loads(SETTINGS.read_text())
    qwen = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                        local_model_path=settings['local_model_path'])
    prompted, query_proofs = [],[]
    for i,row in enumerate(records):
        path = Path(row['path'])
        if image_sha256(path)!=row['sha256']:
            raise ValueError('Scored original RGB changed before question prefill')
        record = extract_native_features(qwen,path,spec)
        if not torch.equal(record.levels,native['native_full'][i]):
            raise ValueError('Fixed-question pass did not reproduce exact native visual activations')
        prompted.append(final_prefill(qwen,record,query))
        if i in {0,len(records)//2,len(records)-1}:
            query_proofs.append(verify_pixels(qwen,record,path,spec,query))
    native['role_query'] = torch.stack(prompted)
    torch.save({'sha256':[r['sha256'] for r in records],**native},destination/'held_targets.pt')
    return native,choices,proofs,query_proofs


@torch.inference_mode()
def evaluate_locked(triplets, destination):
    if not triplets:
        atomic_json(destination/'result.json',{'scope':'No reviewed motion comparison meets the predeclared tolerance.',
                                               'directions':0,'strict':0})
        return
    records = [p[k] for p in triplets for k in ('anchor','opposite','same')]
    native,choices,proofs,query_proofs = extract_held_targets(records,destination,QUESTION,QUERY_TARGET)
    old = json.loads((DONOR/'scored_manifest.json').read_text())['frames']
    donors = [r for r in old if not r['motion']]
    all_old = torch.load(DONOR/'targets.pt',map_location='cpu',weights_only=True)
    query_old = torch.load(DONOR/'role_queried_target/targets.pt',map_location='cpu',weights_only=True)
    if all_old.pop('image_sha256')!=[r['sha256'] for r in old]:
        raise ValueError('Old fit manifest and target bank weights are misaligned')
    modes = ('native_full','native_fixed_cell','contextual_prefill','coarse_rgb','item_center_geometry')
    banks = {k:dict(zip((r['sha256'] for r in old),all_old[k],strict=True)) for k in modes}
    banks['role_query'] = dict(zip(query_old['sha256'],query_old['activations'],strict=True))
    for key,bank in banks.items():
        if set(bank)&{r['sha256'] for r in records}:
            raise ValueError('A new participant image was already in the original donor bank')
        bank.update(dict(zip((r['sha256'] for r in records),native[key],strict=True)))
    results = {}
    for key,panel in [('strict',[p for p in triplets if p['geometry']['strict']]),('displacement_matched',triplets)]:
        results[key] = {'directions':len(panel),'scores':{k:score_external(donors,panel,bank)
                        for k,bank in banks.items()} if panel else {}}
    atomic_json(destination/'result.json',{'fits_exclusively_on':sorted({r['family'] for r in donors}),
        'scored_families':sorted({r['family'] for r in records}),'directions':len(triplets),
        'native_cache_checks':proofs,'query_cache_checks':query_proofs,'model_choices':choices,'panels':results})


def run():
    evaluate_locked(lock_frames(),OUT)


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

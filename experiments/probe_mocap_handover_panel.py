"""Freeze the sole-grip validation and score the native and prompted targets."""
import json
from math import hypot
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from experiments.prepare_genoa_handover import frame_at
from experiments.prepare_mocap_handover_panel import (
    CROP_HEIGHT, HOLD_WINDOW, MAX_ROLE_METERS, MIN_DIRECTION_COS, OUT, THUMB_CROP,
    rotation_angle, track_tables, vector_angle,
)
from experiments.probe_genoa_handover import graph_for
from experiments.probe_sequential_held_replication import evaluate_locked
from experiments.probe_sequential_same_take import cell, cosine, displacement, marked_center
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256


def geometry(before, after, same, frames):
    role = displacement(before,after)
    same_vector = displacement(same,before) if frames[2]<frames[0] else displacement(after,same)
    role_distance = hypot(*role)
    control_distance = hypot(*same_vector)
    difference = abs(role_distance-control_distance)
    same_cell = cell(before,(1920,CROP_HEIGHT))==cell(after,(1920,CROP_HEIGHT))==cell(same,(1920,CROP_HEIGHT))
    direction = cosine(role,same_vector)
    matched = difference<=max(16.,.25*role_distance) and direction>=.70
    return {'same_location':same_cell,'matched_motion':matched,'strict':bool(same_cell and matched and role_distance<=96.),
            'role_distance_px':role_distance,'motion_distance_px':control_distance,'difference_px':difference,
            'cosine':direction,'role_vector_px':role,'motion_vector_px':same_vector}


def select(candidate, sheet, note):
    track = OUT/'track'/f'{candidate["direction"]}.csv'
    if image_sha256(track)!=candidate['track_sha256']:
        raise ValueError(f'Synchronized motion capture changed: {track}')
    times,positions,rotations,phases,_ = track_tables(track.read_bytes())
    fps,_,_,offset,_ = candidate['synchronization']
    by_frame = {mark['frame']:mark for mark in sheet['marks']}
    reviewed = {}
    for key,stage in (('before','reach'),('after','retreat')):
        rows = []
        for frame,x,y in note[key]:
            center = marked_center((x,y),by_frame[frame],crop=THUMB_CROP,tile=sheet['tile'])
            index = int(np.argmin(abs(times-(frame/fps-offset))))
            if (phases[index]==stage and abs(times[index]+offset-frame/fps)<=.016
                    and np.isfinite(positions[index]).all()):
                rows.append((frame,center,index))
        reviewed[key] = rows
    choices, minimum = [], None
    for a,pa,ia in reviewed['before']:
        for b,pb,ib in reviewed['after']:
            delta = positions[ib]-positions[ia]
            length = float(np.linalg.norm(delta))
            nearest = {'frames':[a,b], 'world_distance_m':length, 'image_distance_px':hypot(*displacement(pa,pb))}
            if minimum is None or length<minimum['world_distance_m']:
                minimum = nearest
            if not .005<=length<=MAX_ROLE_METERS:
                continue
            motions = [r for r in reviewed['before'] if 3<=a-r[0]<=HOLD_WINDOW]
            motions += [r for r in reviewed['after'] if 3<=r[0]-b<=HOLD_WINDOW]
            for c,pc,ic in motions:
                control = positions[ia]-positions[ic] if c<a else positions[ic]-positions[ib]
                control_length = float(np.linalg.norm(control))
                mismatch = abs(length-control_length)
                direction = vector_angle(delta,control)
                if mismatch>max(.018,.30*length) or direction<MIN_DIRECTION_COS:
                    continue
                projected = geometry(pa,pb,pc,(a,b,c))
                if not projected['matched_motion']:
                    continue
                world = {'role_distance_m':length,'motion_distance_m':control_length,'cosine':direction,
                         'role_rotation_deg':rotation_angle(rotations[ia],rotations[ib]),
                         'track_samples':[ia,ib,ic],'positions_m':positions[[ia,ib,ic]].tolist()}
                rank = (not projected['strict'],projected['role_distance_px'],mismatch,b-a,a,b,c)
                choices.append((rank,(a,b,c),(pa,pb,pc),projected,world))
    selected = min(choices,key=lambda x:x[0])[1:] if choices else None
    return selected, {'eligible_triplets':len(choices),'eligible_strict':sum(choice[3]['strict'] for choice in choices),
                      'aligned_sole_counts':{k:len(v) for k,v in reviewed.items()},'closest_world_pair':minimum}


def lock():
    source = OUT/'shortlist.json'
    expanded = OUT/'expanded_review/sheets.json'
    marks_path = OUT/'expanded_review/grip_marks.json'
    notes = json.loads(marks_path.read_text())
    sheets = json.loads(expanded.read_text())
    if image_sha256(source)!=sheets['shortlist_sha256']:
        raise ValueError('Expanded review and source shortlist do not match')
    by_take = {r['direction']:r for r in sheets['sheets']}
    available = [r for r in json.loads(source.read_text())['records'] if 'shortlist' in r]
    if set(notes)!=set(by_take) or set(notes)!={r['direction'] for r in available}:
        raise ValueError('Every shortlisted trial requires an explicit visual decision')
    parent = OUT/'reviewed'
    parent.mkdir(exist_ok=False)
    cases,diagnostics = [],[]
    for candidate in available:
        take = candidate['direction']
        note = notes[take]
        sheet = by_take[take]
        clip = Path(candidate['path'])
        if (image_sha256(Path(sheet['sheet']))!=sheet['sheet_sha256']
                or image_sha256(clip)!=sheet['source_sha256'] or sheet['source_sha256']!=candidate['clip_sha256']
                or note['giver_side'] not in ('left','right')):
            raise ValueError('The selected clip, review panel or visual role direction changed')
        selected, diagnostic = select(candidate,sheet,note)
        diagnostics.append({'direction':take, **diagnostic})
        if selected is None:
            continue
        frame_numbers,centers,alignment,world = selected
        giver = note['giver_side']
        receiver = 'left' if giver=='right' else 'right'
        main_roles = (giver,receiver,giver if frame_numbers[2]<frame_numbers[0] else receiver)
        fitted = []
        for i,(frame,center,holder) in enumerate(zip(frame_numbers,centers,main_roles,strict=True)):
            rgb = frame_at(clip,frame)[:CROP_HEIGHT]
            path = parent/f'{candidate["direction"]}_{frame}.png'
            Image.fromarray(rgb).save(path)
            with Image.open(path) as saved:
                if rgb.shape!=(CROP_HEIGHT,1920,3) or not np.array_equal(np.asarray(saved),rgb):
                    raise ValueError('Stored RGB differs from the locked fixed camera crop')
            location = cell(center,(1920,CROP_HEIGHT))
            graph = canonical_graph_json(graph_for(holder,location,'cardboard box'))
            fitted.append({'family':candidate['family'],'position':candidate['direction'],
                           'frame':frame,'holder':holder,'path':str(path),'sha256':image_sha256(path),
                           'graph':graph,'graph_cell':location,'center_px':center,'motion':i==2})
        baseline,transfer,motion = fitted
        anchor,opposite = (baseline,transfer) if motion['holder']==baseline['holder'] else (transfer,baseline)
        cases.append({'id':take,'anchor':anchor,'opposite':opposite,'same':motion,'geometry':alignment,'world':world})
    atomic_json(OUT/'scored_manifest.json',{'review_sha256':image_sha256(marks_path),'shortlist_sha256':image_sha256(source),
                                          'expanded_review_sha256':image_sha256(expanded),
                                          'comparisons':cases,'diagnostics':diagnostics})
    return cases


if __name__=='__main__':
    torch.set_num_threads(8)
    evaluate_locked(lock(),OUT)

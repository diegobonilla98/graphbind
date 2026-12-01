"""Score graph-only reconstruction on verified basketball transfers."""
import json
from math import dist
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from experiments.prepare_ball_handover import (
    CROP_HEIGHT, MAX_ROLE_METERS, OUT, THUMB_CROP, candidates, marker_profile,
)
from experiments.prepare_genoa_handover import frame_at
from experiments.probe_genoa_handover import graph_for
from experiments.probe_genoa_motion_control import cell
from experiments.probe_mocap_handover_panel import geometry
from experiments.probe_role_query_transfer import score_external
from experiments.probe_sequential_held_replication import extract_held_targets
from experiments.probe_sequential_same_take import PRIMARY_LIMIT, marked_center
from experiments.verify_ball_handover_geometry import PHASE_REVIEW
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256


QUESTION = ('Which person is visibly supporting the basketball with their hands? '
            'A: the person on the {first}. B: the person on the {second}. Answer A or B.')
QUERY = 'Which person is visibly supporting the basketball? Answer using only the word left or right.'
DESTINATION = OUT/'scored'


def visually_locked():
    source = PHASE_REVIEW/'sheets.json'
    review = PHASE_REVIEW/'grip_review.json'
    sheets = json.loads(source.read_text())
    if sheets['shortlist_sha256']!=image_sha256(OUT/'shortlist.json'):
        raise ValueError('The expanded review sources do not match the phase screen')
    rows = sheets['records']
    marks = json.loads(review.read_text())
    if set(marks)!={r['direction'] for r in rows}:
        raise ValueError('Every shown take requires a sole-grip decision')
    destination = DESTINATION/'frames'
    destination.mkdir(parents=True,exist_ok=False)
    donors, tests, close, decisions = [],[],[],[]
    for take in rows:
        decision = marks[take['direction']]
        sheet,clip = Path(take['sheet']),Path(take['clip'])
        if (image_sha256(sheet),image_sha256(clip))!=(take['sheet_sha256'],take['clip_sha256']):
            raise ValueError('A locked review input changed')
        giver = decision['giver']
        if giver not in ('left','right'):
            raise ValueError('Specify giver relative to the original camera')
        receiver = 'right' if giver=='left' else 'left'
        approved = {int(f):marked_center(xy,take['review_tiles'][str(f)],crop=THUMB_CROP,tile=take['tile'])
                    for f,xy in decision['sole'].items()}
        before,after = (set(approved).intersection(frames) for frames in take['marker_frames'])
        if len(before)+len(after)!=len(approved):
            raise ValueError('Approved frame lacks the locked phase and hand-marker evidence')
        report = {'direction':take['direction'],'split':take['split'],'approved_frames':sorted(approved)}
        decisions.append(report)

        def export(frame, holder, motion):
            path = destination/f'{take["direction"]}_f{frame:03}.png'
            rgb = frame_at(clip,frame)[:CROP_HEIGHT]
            Image.fromarray(rgb).save(path)
            with Image.open(path) as locked:
                if not np.array_equal(np.asarray(locked),rgb) or rgb.shape!=(CROP_HEIGHT,1920,3):
                    raise ValueError('The model image differs from its fixed camera crop')
            center = approved[frame]
            where = cell(center,(1920,CROP_HEIGHT))
            return {'family':take['family'],'position':take['direction'],'frame':frame,'holder':holder,
                    'path':str(path),'sha256':image_sha256(path),'motion':motion,
                    'center_px':center,'graph_cell':where,'graph':canonical_graph_json(graph_for(holder,where,'basketball'))}

        if take['split']=='fit':
            if before and after:
                donors.extend((export(max(before),giver,False),export(min(after),receiver,False)))
            continue
        track = Path(take['track'])
        if image_sha256(track)!=take['track_sha256']:
            raise ValueError('The locked trajectory changed')
        profile = marker_profile(track.read_bytes(),take['direction'])
        world = candidates(profile,take['synchronization'],limit=None)
        options = []
        for trial in world['shortlist']:
            frames = trial['frames']
            if set(frames)<=set(approved):
                pixel = geometry(*(approved[f] for f in frames),frames)
                if pixel['matched_motion']:
                    options.append((trial,pixel))
        report['visual_triplets'] = len(options)
        report['visual_strict'] = sum(p['strict'] for _,p in options)
        if options:
            trial,pixel = min(options,key=lambda p:(not p[1]['strict'],not p[1]['same_location'],
                                                   p[1]['role_distance_px'],p[1]['difference_px'],p[0]['frames']))
            a,b,c = trial['frames']
            first,second = export(a,giver,False),export(b,receiver,False)
            anchor,opposite = (first,second) if c<a else (second,first)
            tests.append({'id':take['direction'],'anchor':anchor,'opposite':opposite,'same':export(c,anchor['holder'],True),
                          'geometry':pixel,'world':trial})
            continue
        times,xyz,*_ = profile
        fps,_,_,offset,_ = take['synchronization']
        indices = {f:int(np.argmin(abs(times-(f/fps-offset)))) for f in approved}
        near = [(dist(approved[a],approved[b]),dist(xyz[indices[a]],xyz[indices[b]]),a,b)
                for a in before for b in after
                if cell(approved[a],(1920,CROP_HEIGHT))==cell(approved[b],(1920,CROP_HEIGHT))]
        near = [v for v in near if v[0]<=PRIMARY_LIMIT and v[1]<=MAX_ROLE_METERS]
        report['close_opposite_holders_without_matched_motion'] = len(near)
        if near:
            px,meters,a,b = min(near)
            first,second = export(a,giver,False),export(b,receiver,False)
            close.append({'id':take['direction'],'anchor':first,'opposite':second,
                          'role_distance_px':px,'role_distance_m':meters})
    atomic_json(DESTINATION/'scored_manifest.json',{'geometry_sha256':image_sha256(source),
        'review_sha256':image_sha256(review),'donors':donors,'comparisons':tests,'close_pairs':close,'review':decisions})
    return donors,tests,close


@torch.inference_mode()
def run():
    donors,tests,close = visually_locked()
    families = sorted({r['family'] for r in donors})
    held = sorted({r['anchor']['family'] for r in tests+close})
    if set(families)&set(held):
        raise ValueError('Held participants appear in the fit')
    result = {'fit_families':families,'held_families':held,'comparisons':len(tests),'close_pairs_without_motion':len(close),
              'strict':sum(r['geometry']['strict'] for r in tests)}
    if len(families)<2 or not (tests or close):
        result['reason'] = 'Insufficient holdout comparisons or donor families for held-family amplitude fitting'
        atomic_json(DESTINATION/'result.json',result)
        return
    frames = donors+[p[k] for p in tests for k in ('anchor','opposite','same')]
    frames += [p[k] for p in close for k in ('anchor','opposite')]
    if len({r['sha256'] for r in frames})!=len(frames):
        raise ValueError('Duplicate source pixel bytes in model panel')
    targets,guess,checks,prompt_checks = extract_held_targets(frames,DESTINATION,QUESTION,QUERY)
    banks = {k:dict(zip((r['sha256'] for r in frames),v,strict=True)) for k,v in targets.items()}
    panels = {'world_and_pixel_matched':tests,'strict_same_cell':[r for r in tests if r['geometry']['strict']]}
    result.update(panels={key:{'directions':len(panel),'scores':{k:score_external(donors,panel,b) for k,b in banks.items()}
                               if panel else {}} for key,panel in panels.items()},
                  direct_choices=guess,native_cache_checks=checks,query_cache_checks=prompt_checks)
    if close:
        paired = [r | {'same':r['anchor']} for r in close]
        all_scores = {k:score_external(donors,paired,b) for k,b in banks.items()}
        result['close_pair_scores'] = {k:{m:v[m] for m in ('fve','vs_blind','accuracy','image_scores','fits')}
                                       for k,v in all_scores.items()}
    atomic_json(DESTINATION/'result.json',result)


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

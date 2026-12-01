"""Lock projected ball geometry and show diverse candidate frames for sole-grip review."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiments.prepare_ball_handover import CROP_HEIGHT, OUT, THUMB_CROP, candidates, marker_profile
from experiments.prepare_genoa_handover import frame_at
from experiments.probe_mocap_handover_panel import geometry
from graphbind.image_data import atomic_json, image_sha256


REVIEW = OUT/'geometry_review'
ROI = (625,135,1175,485)
TILE = (306,218)
PHASE_REVIEW = OUT/'phase_review'


def orange_ball(bgr):
    x0,y0,x1,y1 = ROI
    hsv = cv2.cvtColor(bgr[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,(3,113,92),(34,255,255))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours,key=cv2.contourArea)
    x,y,w,h = cv2.boundingRect(contour)
    if (not (65<=w<=165 and 65<=h<=165) or x<2 or y<2 or x+w>=x1-x0-2 or y+h>=y1-y0-2
            or not .76<=w/h<=1.30 or cv2.contourArea(contour)<.53*w*h):
        return None
    return {'center_px':[round(x0+x+w/2),round(y0+y+h/2)],'box_px':[x0+x,y0+y,w,h],
            'area_px':float(cv2.contourArea(contour))}


def observations(clip, frames):
    video = cv2.VideoCapture(clip)
    results = {}
    try:
        for frame in range(max(frames,default=-1)+1):
            valid,bgr = video.read()
            if not valid or bgr.shape!=(1080,1920,3):
                raise ValueError(f'Failed to read source frame {frame} of {clip}')
            if frame in frames:
                results[frame] = (orange_ball(bgr),bgr)
    finally:
        video.release()
    return results


def choose(row, world, obs):
    eligible = []
    for proposal in world['shortlist']:
        frames = proposal['frames']
        positions = [obs[frame][0] for frame in frames]
        if any(p is None for p in positions):
            continue
        xy = [p['center_px'] for p in positions]
        metrics = geometry(*xy,frames)
        if metrics['matched_motion']:
            rank = (not metrics['strict'],not metrics['same_location'],metrics['role_distance_px'],
                    metrics['difference_px'],tuple(frames))
            eligible.append((rank,{'world':proposal,'pixel':metrics}))
    ranked = [trial for _,trial in sorted(eligible,key=lambda x:x[0])]
    picked = []
    for tier in (True,False):
        selected = [t for t in ranked if t['pixel']['strict']==tier]
        for trial in selected:
            a,b,c = trial['world']['frames']
            if all((a,b)!=(p['world']['frames'][0],p['world']['frames'][1]) for p in picked):
                picked.append(trial)
            if sum(p['pixel']['strict']==tier for p in picked)>=5:
                break
    # Confirm margin around the apparent release before trusting an automatic shortlist.
    if row['split']=='fit':
        wait = [sorted(f for f in stage if obs[f][0] is not None) for stage in world['marker_frames']]
        fit_candidates = [stage[::max(1,len(stage)//5)] for stage in wait]
    else:
        fit_candidates = []
    return picked,fit_candidates,{'pixel_matched':len(ranked),'pixel_strict':sum(t['pixel']['strict'] for t in ranked)}


def make_sheet(row, frames, obs):
    width,height = TILE
    stride = height+22
    montage = Image.new('RGB',(4*width,stride*((len(frames)+3)//4)),'#eee')
    draw = ImageDraw.Draw(montage)
    sx0,sy0,sx1,sy1 = THUMB_CROP
    for i,frame in enumerate(frames):
        box,bgr = obs[frame]
        x,y = i%4*width,i//4*stride
        rgb = Image.fromarray(bgr[:,:,::-1]).crop(THUMB_CROP).resize(TILE)
        montage.paste(rgb,(x,y+21))
        draw.text((x+3,y+2),f'{row["direction"]} f{frame}',fill='black')
        px,py = box['center_px']
        mx = x+width*(px-sx0)/(sx1-sx0)
        my = y+21+height*(py-sy0)/(sy1-sy0)
        draw.rectangle((mx-2,my-2,mx+2,my+2),outline='#d100ff')
    path = REVIEW/f'{row["direction"]}.jpg'
    montage.save(path,quality=96)
    return {'sheet':str(path),'sheet_sha256':image_sha256(path)}


def run():
    cv2.setNumThreads(2)
    REVIEW.mkdir(exist_ok=False)
    src = OUT/'shortlist.json'
    records = []
    for row in json.loads(src.read_text())['records']:
        if 'marker_frames' not in row:
            continue
        inputs = (Path(row['track']),Path(row['clip']))
        if tuple(image_sha256(p) for p in inputs)!=(row['track_sha256'],row['clip_sha256']):
            raise ValueError(f'Source changed for {row["direction"]}')
        profile = marker_profile(inputs[0].read_bytes(),row['direction'])
        world = candidates(profile,row['synchronization'],limit=None)
        if world['world_matched']!=row['world_matched']:
            raise ValueError('Source world-geometry replay differs from the original screen')
        needed = set(sum(world['marker_frames'],[]))
        observed = observations(row['clip'],needed)
        choices,fit,counts = choose(row,world,observed)
        frames = sorted(set(sum(fit,[]))|{n for t in choices for n in t['world']['frames']})
        record = {k:row[k] for k in ('direction','family','split','clip','clip_sha256','synchronization')}
        record.update(counts,triplets=choices,fit_candidates=fit,
                      centers={str(f):observed[f][0] for f in frames})
        if frames:
            record.update(make_sheet(row,frames,observed))
        records.append(record)
    atomic_json(REVIEW/'geometry.json',{'source_sha256':image_sha256(src),'crop':[0,0,1920,CROP_HEIGHT],
        'roi':ROI,'scope':'All originally eligible world-motion options replayed. Orange-circle image localization '
        'precedes and remains blind to graph or activation scoring. Every frame used needs explicit visual clearance.',
        'records':records})


def phase_review():
    PHASE_REVIEW.mkdir(exist_ok=False)
    source = OUT/'shortlist.json'
    out = []
    for row in json.loads(source.read_text())['records']:
        if 'synchronization' not in row or (row['split']=='held' and not row['world_matched']):
            continue
        path = Path(row['clip'])
        if image_sha256(path)!=row['clip_sha256']:
            raise ValueError('Changed source while making phase review')
        before,after = row['marker_frames']
        frames = sorted(set(before[-8:] + before[:-8:3] + after[:10] + after[10::3]))
        w,h = 285,205
        stride = h+22
        sheet = Image.new('RGB',(5*w,stride*((len(frames)+4)//5)),'#eee')
        draw = ImageDraw.Draw(sheet)
        marks = {}
        for i,frame in enumerate(frames):
            x,y = i%5*w,i//5*stride
            photo = Image.fromarray(frame_at(path,frame)).crop(THUMB_CROP).resize((w,h))
            sheet.paste(photo,(x,y+20))
            draw.text((x+3,y+2),f'{row["direction"]} f{frame}',fill='black')
            marks[str(frame)] = {'origin':[x,y+20]}
        path = PHASE_REVIEW/f'{row["direction"]}.jpg'
        sheet.save(path,quality=95)
        out.append({k:row[k] for k in ('direction','family','split','clip','clip_sha256','synchronization',
                                      'track','track_sha256','marker_frames')} |
                   {'sheet':str(path),'sheet_sha256':image_sha256(path),'review_tiles':marks,'tile':[w,h]})
    atomic_json(PHASE_REVIEW/'sheets.json',{'shortlist_sha256':image_sha256(source),'records':out,
        'scope':'Review marker-positive windows with distinct samples for both roles. Visual center marks replace '
                'automatic orange extraction where grips occlude the colored ball. All world and RGB geometry '
                'limits are unchanged. Fit donor anchors require complete pairs with verified sole grips.'})


if __name__=='__main__':
    run()

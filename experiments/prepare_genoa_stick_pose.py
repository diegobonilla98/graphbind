"""Nominate reciprocal holds at matched projected stick poses from pinned Genoa RGB."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from math import dist
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiments.prepare_genoa_handover import CATALOG, DATASET, DESTINATION, frame_at, read_url
from experiments.probe_genoa_motion_control import cell
from graphbind.image_data import atomic_json, image_sha256

OUT = DESTINATION/'red_stick_pose'
ROI = (542,240,1050,486)
THUMB = (300,155)
MAX_CENTER_PX = 18
MAX_ANGLE_DEG = 16
MAX_RELATIVE_LENGTH = .25
MIN_SECOND_POSE_PX = 26
MAX_SECOND_POSE_PX = 120
MIN_COSINE = .75
MAX_MATCHES_PER_FAMILY = 12


def red_mask(rgb):
    h,s,v = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    return ((h<=11)|(h>=167))&(s>=110)&(v>=70)


def rod(mask, image):
    x0,y0,_,_ = ROI
    joined = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_ = cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    choices = []
    for contour in contours:
        (x,y),(w,h),angle = cv2.minAreaRect(contour)
        long,short = max(w,h),min(w,h)
        area = cv2.contourArea(contour)
        if not (19<=long<=100 and 2<=short<=19 and long/short>=2.4 and area>=34):
            continue
        angle = (angle+(90 if h>w else 0))%180
        fill = area/(long*short)
        if fill<.49:
            continue
        choices.append((area*fill,{'frame':image,'center_px':[x+x0,y+y0],
                                    'length_px':long,'width_px':short,'axis_deg':angle,'contour_area':area}))
    return max(choices,key=lambda pair:pair[0])[1] if choices else None


def read_tracks(clip):
    path = Path(clip['path'])
    if image_sha256(path)!=clip['sha256']:
        raise ValueError(f'Pinned Genoa bytes have changed at {path}')
    video = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok,bgr = video.read()
            if not ok:
                break
            if bgr.shape!=(720,1280,3):
                raise ValueError(f'Unexpected source image size for {path}')
            x0,y0,x1,y1 = ROI
            frames.append(bgr[y0:y1,x0:x1,::-1])
    finally:
        video.release()
    if len(frames)!=clip['frames']:
        raise ValueError(f'Incomplete RGB decode for {path}')
    stack = np.stack([red_mask(im) for im in frames])
    static = stack.mean(0)>.36
    found = [rod(mask&~static,i) for i,mask in enumerate(stack)]
    return {r['frame']:r | {'configuration':clip['configuration']} for r in found if r is not None}


def matching(a,b):
    center = dist(a['center_px'],b['center_px'])
    raw = abs(a['axis_deg']-b['axis_deg'])
    angle = min(raw,180-raw)
    length_error = abs(a['length_px']-b['length_px'])/max(a['length_px'],b['length_px'])
    if (center<=MAX_CENTER_PX and angle<=MAX_ANGLE_DEG and length_error<=MAX_RELATIVE_LENGTH
            and cell(a['center_px'],(1280,720))==cell(b['center_px'],(1280,720))):
        return {'center_delta_px':center,'angle_delta_deg':angle,'relative_length_delta':length_error,
                'frames':[a,b]}
    return None


def two_poses(pairs):
    candidates = []
    for i,p in enumerate(pairs):
        a0,b0 = p['frames']
        for q in pairs[i+1:]:
            a1,b1 = q['frames']
            if a0['configuration']!=a1['configuration'] or b0['configuration']!=b1['configuration']:
                continue
            if abs(a1['frame']-a0['frame'])<2 or abs(b1['frame']-b0['frame'])<2:
                continue
            d1 = np.asarray(a1['center_px'])-np.asarray(a0['center_px'])
            d2 = np.asarray(b1['center_px'])-np.asarray(b0['center_px'])
            m1,m2 = np.linalg.norm(d1),np.linalg.norm(d2)
            if min(m1,m2)<MIN_SECOND_POSE_PX or max(m1,m2)>MAX_SECOND_POSE_PX or abs(m1-m2)>.35*max(m1,m2):
                continue
            cosine = np.dot(d1,d2)/(m1*m2)
            if cosine<MIN_COSINE:
                continue
            candidates.append({'pairs':[p,q],'same_holder_move_px':[float(m1),float(m2)],
                               'cosine':float(cosine)})
    return sorted(candidates,key=lambda r:max(p['center_delta_px'] for p in r['pairs']))


def sheet(family, records, clips, path):
    w,h = THUMB
    canvas = Image.new('RGB',(3*w,(h+23)*((len(records)+2)//3)),'white')
    draw = ImageDraw.Draw(canvas)
    for i,row in enumerate(records):
        col,row_index = i%3,i//3
        x,y = col*w,row_index*(h+23)
        frame = row['frame']
        photo = Image.fromarray(frame_at(clips[row['configuration']]['path'],frame)).crop(ROI).resize(THUMB)
        canvas.paste(photo,(x,y+20))
        px,py = row['center_px']
        ox,oy,x1,y1 = ROI
        cx,cy = x+(px-ox)*w/(x1-ox),y+20+(py-oy)*h/(y1-oy)
        draw.ellipse((cx-3,cy-3,cx+3,cy+3),outline='#22ff22',width=1)
        draw.text((x+4,y+2),f'{family.removeprefix("volunteer_")} cfg {row["configuration"]} f{frame}',fill='black')
    canvas.save(path,quality=93)


def screen(out: Path, clips: list[dict], source: Path):
    protocol = out/'protocol.json'
    atomic_json(protocol,{'dataset':DATASET,'source_sha256':image_sha256(source),'clips':clips,'roi':ROI,
        'limits':{'center_px':MAX_CENTER_PX,'axis_deg':MAX_ANGLE_DEG,'relative_length':MAX_RELATIVE_LENGTH,
                  'move_px':[MIN_SECOND_POSE_PX,MAX_SECOND_POSE_PX],'direction_cosine':MIN_COSINE},
        'design':'Use the moving red rod silhouette to nominate matches. A projected pose is not a tracked '
                 'world pose. Exact sole holder, visible rod and absence of competing contact require review '
                 'before any encoder score. Use one camera viewport and hold out whole participant pairs.'})
    grouped = defaultdict(dict)
    tracks = {}
    for clip in clips:
        family,cfg = clip['family'],clip['configuration']
        grouped[family][cfg] = clip
        tracks[family,cfg] = read_tracks(clip)
    result = []
    for family,group in sorted(grouped.items()):
        raw = [m for a,b in product(*(tracks[family,cfg].values() for cfg in sorted(group)))
               if (m:=matching(a,b)) is not None]
        pairs = sorted(raw,key=lambda r:r['center_delta_px']+.3*r['angle_delta_deg'])
        crossed = two_poses(pairs)
        window = {tuple((v['configuration'],v['frame']) for v in pair['frames'])
                  for cross in crossed for pair in cross['pairs']}
        keep = []
        for pair in pairs:
            key = tuple((r['configuration'],r['frame']) for r in pair['frames'])
            if key in window or len(keep)<MAX_MATCHES_PER_FAMILY:
                keep.append(pair)
        nominated = {(r['configuration'],r['frame']):r for p in keep for r in p['frames']}
        dst = out/f'{family}_pose_review.jpg'
        if nominated:
            sheet(family,[nominated[k] for k in sorted(nominated)],group,dst)
        rows = {cfg:list(tracks[family,cfg].values()) for cfg in sorted(group)}
        result.append({'family':family,'tracks':rows,'candidates':keep,
                       'all_match_count':len(pairs),'crosses':crossed,
                       'review_path':str(dst) if nominated else None,
                       'review_sha256':image_sha256(dst) if nominated else None})
    atomic_json(out/'screen.json',{'protocol_sha256':image_sha256(protocol),'families':result})


def run():
    source = DESTINATION/'clip_provenance.json'
    clips = [r for r in json.loads(source.read_text())['records'] if r['item']=='red stick']
    if len(clips)!=18 or any(r['configuration'] not in {7,23} for r in clips):
        raise ValueError('Expected all 18 pinned no-approach red-stick clips')
    OUT.mkdir(exist_ok=True)
    screen(OUT,clips,source)


def approach_screen():
    out = OUT/'with_approach'
    clip_dir = out/'clips'
    clip_dir.mkdir(parents=True,exist_ok=False)
    remote = json.loads(read_url(CATALOG,6_000_000))
    if remote['version']!=3 or remote['doi']['id']!='10.17632/cyr9gmhspy.3':
        raise ValueError('Genoa collection identity changed')
    pattern = re.compile(r'(volunteer_\d+_volunteer_\d+) (15|31)\.m4v',re.IGNORECASE)
    entries = []
    for row in remote['files']:
        m = pattern.fullmatch(row['filename'])
        if not m:
            continue
        info = row['content_details']
        entries.append({'family':m[1],'configuration':int(m[2]),'name':row['filename'],
                        'item':'red stick','url':info['download_url'],'size':info['size'],
                        'sha256':info['sha256_hash']})
    if len(entries)!=18 or sum(e['size'] for e in entries)>150_000_000:
        raise ValueError('The reciprocal approach archive differs from its expected size or scope')
    source = out/'source.json'
    atomic_json(source,{'dataset':DATASET,'records':entries})

    def fetch(entry):
        blob = read_url(entry['url'],entry['size'])
        if len(blob)!=entry['size'] or sha256(blob).hexdigest()!=entry['sha256']:
            raise ValueError(f'Pinned RGB hash differs for {entry["name"]}')
        path = clip_dir/entry['name']
        path.write_bytes(blob)
        video = cv2.VideoCapture(str(path))
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        video.release()
        if count<1:
            raise ValueError(f'Cannot decode {path}')
        return entry | {'path':str(path),'frames':count}

    with ThreadPoolExecutor(max_workers=4) as pool:
        clips = list(pool.map(fetch,entries))
    screen(out,clips,source)


if __name__=='__main__':
    run()

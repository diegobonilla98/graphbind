"""Find close physical basketball transfers using independent hand-marker traces."""
import csv
from hashlib import sha256
import io
from pathlib import Path
import zipfile

import fsspec
import numpy as np
from PIL import Image, ImageDraw

from experiments.prepare_genoa_handover import frame_at
from experiments.prepare_mocap_handover_panel import (
    ARCHIVE, CROP_HEIGHT, DESTINATION, HOLD_WINDOW, MAX_ROLE_METERS, MIN_DIRECTION_COS, RECORD, ROOT,
    THUMB_CROP, THUMB_SIZE, alignment, member_bytes, track_tables, vector_angle,
)
from experiments.prepare_sequential_held_replication import HELD
from experiments.prepare_sequential_handover_review import ARCHIVES
from graphbind.image_data import atomic_json, image_sha256


OUT = DESTINATION/'basketball_marker_matched'
CAMERA = 'Kinect_1'
NEAR_HOLD = .025
AWAY = .035
ANCHOR_SAMPLES = 48


def marker_profile(raw, direction):
    times,xyz,_,phases,borders = track_tables(raw)
    participants = direction.split('_')
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    hands = np.array([[[[float(row[f'Bone Marker:{participant}:{side}FIN:Position:{axis}'] or 'nan')
                         for axis in 'XYZ'] for side in 'LR'] for participant in participants] for row in rows])
    distances = np.linalg.norm(hands-xyz[:,None,None,:],axis=-1)
    reach = np.where(np.array(phases)=='reach')[0]
    retreat = np.where(np.array(phases)=='retreat')[0]
    edge = (distances[reach[:ANCHOR_SAMPLES],0],distances[retreat[-ANCHOR_SAMPLES:],1])
    if any(np.isfinite(endpoint).all(1).sum()<ANCHOR_SAMPLES//2 for endpoint in edge):
        raise ValueError('Too few marker samples in reference sole-hold windows')
    reference = np.stack([np.nanmedian(endpoint,axis=0) for endpoint in edge])
    if np.any((reference<.09)|(reference>.34)):
        raise ValueError('Implausible object-to-hand marker reference')
    return times,xyz,np.asarray(phases),distances,reference,borders


def candidates(profile,sync,limit=12):
    times,xyz,phases,distances,reference,_ = profile
    fps,reach,retreat,offset,count = sync
    frames = tuple(range(max(0,reach-HOLD_WINDOW),reach+1))+tuple(range(retreat,min(count,retreat+HOLD_WINDOW+1)))
    boundaries = [[],[]]
    for frame in frames:
        index = int(np.argmin(abs(times-(frame/fps-offset))))
        role = int(frame>=retreat)
        phase = ('reach','retreat')[role]
        delta = distances[index]-reference
        if (phases[index]==phase and abs(times[index]+offset-frame/fps)<=.016 and np.isfinite(delta).all()
                and np.max(abs(delta[role]))<=NEAR_HOLD and np.min(delta[1-role])>=AWAY):
            boundaries[role].append((frame,index))
    before,after = boundaries
    options, pairs = [],[]
    for a,ia in before:
        for b,ib in after:
            move = xyz[ib]-xyz[ia]
            length = float(np.linalg.norm(move))
            pairs.append((length,a,b))
            if not .005<=length<=MAX_ROLE_METERS:
                continue
            motion = [(c,ic,xyz[ia]-xyz[ic]) for c,ic in before if 3<=a-c<=HOLD_WINDOW]
            motion += [(c,ic,xyz[ic]-xyz[ib]) for c,ic in after if 3<=c-b<=HOLD_WINDOW]
            for c,ic,vector in motion:
                distance = float(np.linalg.norm(vector))
                error = abs(length-distance)
                direction = vector_angle(move,vector)
                if error<=max(.018,.30*length) and direction>=MIN_DIRECTION_COS:
                    options.append(((length+.5*error,b-a,a,b,c),{'frames':[a,b,c],'track_samples':[ia,ib,ic],
                        'role_distance_m':length,'motion_distance_m':distance,'cosine':direction,
                        'world_positions_m':xyz[[ia,ib,ic]].tolist(),'marker_delta_m':(distances[[ia,ib,ic]]-reference).tolist()}))
    return {'world_matched':len(options),'marker_frames':[[f for f,_ in p] for p in boundaries],
            'reference_hand_distances_m':reference.tolist(),'closest_role_pair':min(pairs,default=None),
            'shortlist':[r for _,r in sorted(options)[:limit]]}


def review_sheet(row):
    proposals = row['shortlist']
    frames = sorted({frame for proposal in proposals for frame in proposal['frames']})
    w,h = THUMB_SIZE
    stride = h+23
    canvas = Image.new('RGB',(4*w,stride*((len(frames)+3)//4)),'white')
    draw = ImageDraw.Draw(canvas)
    marks = []
    for i,frame in enumerate(frames):
        x,y = i%4*w,i//4*stride
        image = Image.fromarray(frame_at(row['clip'],frame)).crop(THUMB_CROP).resize(THUMB_SIZE)
        canvas.paste(image,(x,y+21))
        draw.text((x+4,y+3),f'{row["direction"]} f{frame}',fill='black')
        marks.append({'frame':frame,'origin':[x,y+21]})
    path = OUT/'review'/f'{row["direction"]}.jpg'
    canvas.save(path,quality=95)
    return {'sheet':str(path),'sheet_sha256':image_sha256(path),'review_tiles':marks}


def run():
    OUT.mkdir(exist_ok=False)
    for folder in ('clips','tracks','review'):
        (OUT/folder).mkdir()
    protocol = {'source':RECORD,'license':'CC BY 4.0','camera':CAMERA,'object':'basketball',
        'donor_families':sorted(ARCHIVES),'held_families':sorted(HELD),
        'phase_windows_frames':HOLD_WINDOW,'hand_marker_guard_m':{'held_max_deviation':NEAR_HOLD,'away_min':AWAY},
        'hand_reference':'Per-marker median in first 48 consensus reach or last 48 consensus retreat samples, by actor.',
        'raw_rgb_crop':[0,0,1920,CROP_HEIGHT],
        'scope':'Use motion and two hand markers per person to propose sole-grip pairs. Inspect exclusive visible '
                'support before any feature extraction, then apply the previous 14 cm/96 px and same-cell rules. '
                'Use only original four participant pairs for fitting, and eight unused people-pairs for scoring.',
        'screen_max_member_bytes':{'RGB':12_000_000,'pose':2_500_000}}
    atomic_json(OUT/'protocol.json',protocol)
    template = np.load(DESTINATION/'phase_reference_masks.npy')
    records = []
    with fsspec.open(ARCHIVE,block_size=2**20,cache_type='readahead',timeout=25) as stream,zipfile.ZipFile(stream) as z:
        for family in sorted(set(ARCHIVES)|set(HELD)):
            for direction in (family,'_'.join(reversed(family.split('_')))):
                row = {'family':family,'direction':direction,'split':'fit' if family in ARCHIVES else 'held'}
                base = f'{ROOT}/{family}'
                name = f'{direction}_double_basketball'
                try:
                    pose_member = f'{base}/OptiTrack_Global_Frame/{name}.csv'
                    raw,crc = member_bytes(z,pose_member,2_500_000)
                    path = OUT/'tracks'/f'{direction}.csv'
                    path.write_bytes(raw)
                    row.update(track_member=pose_member,track=str(path),track_crc=crc,track_sha256=sha256(raw).hexdigest())
                    profile = marker_profile(raw,direction)
                    clip_member = f'{base}/{CAMERA}/{name}.mp4'
                    raw,crc = member_bytes(z,clip_member,12_000_000)
                    clip = OUT/'clips'/f'{direction}.mp4'
                    clip.write_bytes(raw)
                    row.update(clip_member=clip_member,clip=str(clip),clip_crc=crc,clip_sha256=sha256(raw).hexdigest())
                    sync = alignment(clip,template,profile[-1])
                    if not sync:
                        raise ValueError('Could not synchronize RGB and pose phase boundaries')
                    row['synchronization'] = sync
                    row.update(candidates(profile,sync))
                    if row['shortlist']:
                        row.update(review_sheet(row))
                except (OSError,KeyError,ValueError) as error:
                    row['failed'] = f'{type(error).__name__}: {error}'
                records.append(row)
                atomic_json(OUT/'progress.json',records)
    atomic_json(OUT/'shortlist.json',{'protocol_sha256':image_sha256(OUT/'protocol.json'),'records':records})


if __name__=='__main__':
    run()

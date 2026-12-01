"""Find two item poses observed with either holder in reciprocal physical takes."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile
from zlib import crc32

from aiohttp import ClientResponseError
import fsspec
import numpy as np
from PIL import Image, ImageDraw

from experiments.prepare_genoa_handover import frame_at
from experiments.prepare_mocap_handover_panel import (
    ARCHIVE, CROP_HEIGHT, DESTINATION, RECORD, ROOT, THUMB_CROP, THUMB_SIZE,
    alignment, member_bytes, rotation_angle, track_tables, vector_angle,
)
from experiments.prepare_sequential_handover_review import ARCHIVES
from experiments.prepare_sequential_held_replication import HELD
from graphbind.image_data import atomic_json, image_sha256

OUT = DESTINATION/'crossed_item_pose'
OBJECTS = ('cardboard','laptop','plushtoy','basketball','lbox')
CAMERAS = ('Kinect_1','Kinect_2')
PHASES = ('reach','retreat')
MAX_POSITION_DELTA = .075
MAX_ROTATION_DEG = 20.
POSE_SPAN = (.055,.22)
MIN_MOTION_COSINE = .80
REFERENCE_SAMPLES = 48
HOLD_TOLERANCE = .050
CLEARANCE = .045


def retain(archive, member: str, path: Path, limit: int, cached=None) -> tuple[bytes,dict]:
    info = archive.getinfo(member)
    source = path if path.exists() else cached
    if source and source.exists():
        raw = source.read_bytes()
        if len(raw)!=info.file_size or crc32(raw)!=info.CRC:
            raise ValueError(f'Cached byte mismatch at {member}')
        checksum = f'{info.CRC:08x}'
        path = source
    else:
        raw,checksum = member_bytes(archive,member,limit)
        path.write_bytes(raw)
    return raw,{'member':member,'path':str(path),'crc32':checksum,'sha256':sha256(raw).hexdigest()}


def profile(raw: bytes, direction: str) -> dict:
    times,xyz,rotation,phases,borders = track_tables(raw)
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    people = direction.split('_')
    hands = np.array([[[[float(row[f'Bone Marker:{person}:{hand}FIN:Position:{axis}'] or 'nan')
                         for axis in 'XYZ'] for hand in 'LR'] for person in people] for row in rows])
    distances = np.linalg.norm(hands-xyz[:,None,None,:],axis=-1)
    stages = np.asarray(phases)
    sample = (distances[stages=='reach'][:REFERENCE_SAMPLES,0],
              distances[stages=='retreat'][-REFERENCE_SAMPLES:,1])
    reference = [np.nanmedian(values,axis=0) if np.isfinite(values).all(1).sum()>=24 else [np.nan,np.nan]
                 for values in sample]
    return {'time':times,'xyz':xyz,'rotation':rotation,'phase':stages,'borders':borders,
            'marker_delta':distances-np.asarray(reference)[None,:,:]}


def poses(track: dict, phase: str, sync=None, *, require_markers=True) -> list[dict]:
    if sync is None:
        frames = [(round(t*30),i) for i,t in enumerate(track['time'])]
        frames = list(dict(frames).items())
    else:
        fps,_,_,offset,count = sync
        times = track['time']
        frames = [(i,int(np.argmin(abs(times-(i/fps-offset))))) for i in range(count)]
        frames = [(i,j) for i,j in frames if abs(times[j]+offset-i/fps)<=.016]
    holder = PHASES.index(phase)
    result = []
    for frame,index in frames:
        xyz = track['xyz'][index]
        hand = track['marker_delta'][index]
        if track['phase'][index]!=phase or not np.isfinite(xyz).all():
            continue
        if require_markers and (not np.isfinite(hand).all() or
                np.max(abs(hand[holder]))>HOLD_TOLERANCE or np.min(hand[1-holder])<CLEARANCE):
            continue
        result.append({'frame':frame,'index':index,'xyz':xyz,'rotation':track['rotation'][index],
                       'clearance':float(np.min(hand[1-holder])) if require_markers else None})
    return result


def crossings(a: list[dict], b: list[dict], limit: int=3, *, frame_spacing: int=8) -> dict:
    candidates = []
    near = []
    for first in a:
        for second in b:
            distance = float(np.linalg.norm(first['xyz']-second['xyz']))
            angle = rotation_angle(first['rotation'],second['rotation'])
            if distance<=MAX_POSITION_DELTA and angle is not None:
                near.append((distance,angle))
                if angle<=MAX_ROTATION_DEG:
                    candidates.append((first,second,distance,angle))
    matches = []
    for i,(a0,b0,d0,r0) in enumerate(candidates):
        for a1,b1,d1,r1 in candidates[i+1:]:
            if a1['frame']-a0['frame']<3 or abs(b1['frame']-b0['frame'])<3:
                continue
            ma,mb = a1['xyz']-a0['xyz'],b1['xyz']-b0['xyz']
            da,db = np.linalg.norm(ma),np.linalg.norm(mb)
            cosine = vector_angle(ma,mb)
            if not all(POSE_SPAN[0]<=d<=POSE_SPAN[1] for d in (da,db)):
                continue
            if cosine<MIN_MOTION_COSINE or abs(da-db)>max(.025,.35*min(da,db)):
                continue
            rank = (max(d0,d1),d0+d1,max(r0,r1),-min(da,db))
            record = {'frames':[[a0['frame'],b0['frame']],[a1['frame'],b1['frame']]],
                      'track_samples':[[a0['index'],b0['index']],[a1['index'],b1['index']]],
                      'position_mismatch_m':[d0,d1],'rotation_mismatch_deg':[r0,r1],
                      'same_holder_move_m':[float(da),float(db)],'same_holder_direction_cos':cosine,
                      'clearance_m':[[a0['clearance'],b0['clearance']],[a1['clearance'],b1['clearance']]]}
            matches.append((rank,record))
    shortlist = []
    for _,record in sorted(matches,key=lambda x:x[0]):
        if all(sum(abs(i-j) for left,right in zip(record['frames'],prior['frames'],strict=True)
                   for i,j in zip(left,right,strict=True))>=frame_spacing for prior in shortlist):
            shortlist.append(record)
        if len(shortlist)>=limit:
            break
    return {'candidate_frames':[len(a),len(b)],'near_position_pairs':len(near),
            'min_rotation_in_position_gate':min((angle for _,angle in near),default=None),
            'position_rotation_pairs':len(candidates),'crosses':len(matches),'shortlist':shortlist}


def sheets(group: dict) -> None:
    w,h = THUMB_SIZE
    for camera in CAMERAS:
        photos = []
        for phase in PHASES:
            for p in group['cameras'][camera]['results'][phase]['shortlist']:
                for pos,frame_row in enumerate(p['frames']):
                    for side,frame in enumerate(frame_row):
                        path = group['cameras'][camera]['clips'][side]['path']
                        photos.append((f'{phase} pose {pos+1} take {side+1} f{frame}',
                                       Image.fromarray(frame_at(path,frame)).crop(THUMB_CROP).resize(THUMB_SIZE)))
        if not photos:
            continue
        canvas = Image.new('RGB',(4*w,(h+22)*((len(photos)+3)//4)),'white')
        draw = ImageDraw.Draw(canvas)
        for i,(caption,photo) in enumerate(photos):
            x,y = i%4*w,i//4*(h+22)
            canvas.paste(photo,(x,y+22))
            draw.text((x+4,y+3),caption,fill='black')
        path = OUT/'review'/f'{group["family"]}_{group["item"]}_{camera}.jpg'
        canvas.save(path,quality=94)
        group['cameras'][camera]['review'] = str(path)


def cached_clip(camera: str, name: str, direction: str, item: str) -> Path:
    if camera=='Kinect_1' and item=='basketball':
        return DESTINATION/'basketball_marker_matched/clips'/f'{direction}.mp4'
    return DESTINATION/'clips'/f'{camera}_{name}.mp4'


def investigate(archive, template, family: str, item: str, take_mode: str='double') -> dict:
    directions = (family,'_'.join(reversed(family.split('_'))))
    names = [f'{d}_{take_mode}_{item}' for d in directions]
    base = f'{ROOT}/{family}'
    group = {'family':family,'item':item,'split':'fit' if family in ARCHIVES else 'held',
             'takes':directions,'tracks':[],'cameras':{},'take_mode':take_mode}
    tracks = []
    for direction,name in zip(directions,names,strict=True):
        cached = None
        if take_mode=='double' and item in ('lbox','basketball'):
            folder = 'mocap_matched_lbox/track' if item=='lbox' else 'basketball_marker_matched/tracks'
            cached = DESTINATION/folder/f'{direction}.csv'
        raw,receipt = retain(archive,f'{base}/OptiTrack_Global_Frame/{name}.csv',
                             OUT/'tracks'/f'{name}.csv',2_500_000,cached)
        group['tracks'].append(receipt)
        try:
            tracks.append(profile(raw,direction))
        except ValueError as error:
            group['unusable_pose'] = f'{direction} {error}'
            return group
    require_markers = take_mode=='double'
    group['pose_only'] = {phase:crossings(*(poses(t,phase,require_markers=require_markers) for t in tracks))
                          for phase in PHASES}
    if not any(v['crosses'] for v in group['pose_only'].values()):
        return group
    for camera in CAMERAS:
        view = {'clips':[],'synchronization':[]}
        group['cameras'][camera] = view
        for direction,name,track in zip(directions,names,tracks,strict=True):
            _,receipt = retain(archive,f'{base}/{camera}/{name}.mp4',
                               OUT/'clips'/f'{camera}_{name}.mp4',12_000_000,
                               cached_clip(camera,name,direction,item) if require_markers else None)
            view['clips'].append(receipt)
            view['synchronization'].append(alignment(receipt['path'],template,track['borders']))
        view['results'] = {phase:crossings(*(poses(t,phase,s,require_markers=require_markers)
                                            for t,s in zip(tracks,view['synchronization'],strict=True)))
                           for phase in PHASES} if all(view['synchronization']) else {
                               phase:{'shortlist':[],'unsynchronized':True} for phase in PHASES}
    sheets(group)
    return group


def run(take_mode: str='double') -> None:
    if take_mode not in ('single','double'):
        raise ValueError('The Cornell archive has single- and double-handed takes')
    for folder in ('tracks','clips','review'):
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    protocol = {'source':RECORD,'license':'CC BY 4.0','objects':OBJECTS,'cameras':CAMERAS,
                'partition':{'fit':sorted(ARCHIVES),'held':sorted(HELD)},'take_mode':take_mode,
                'geometry':{'cross_holder_max_m':MAX_POSITION_DELTA,'cross_holder_max_deg':MAX_ROTATION_DEG,
                            'same_holder_pose_span_m':POSE_SPAN,'motion_cosine':MIN_MOTION_COSINE},
                'marker_guard':{'reference_samples':REFERENCE_SAMPLES,'hold_deviation_m':HOLD_TOLERANCE,
                                'other_hand_away_m':CLEARANCE} if take_mode=='double' else None,
                'design':'Keep each item, camera, family and transfer phase fixed. Find two poses observed '
                         'in both reciprocal takes. Require comparable same-holder displacement. Use an '
                         'independent second view to verify the visible sole holder. Single-hand '
                         'takes use only phase and item pose to nominate frames. No model output '
                         'selects frames. The annotation strip below the fixed 1920x990 view is excluded.'}
    atomic_json(OUT/'protocol.json',protocol)
    templates = np.load(DESTINATION/'phase_reference_masks.npy')
    records = []
    with fsspec.open(ARCHIVE,block_size=2**20,cache_type='readahead',timeout=30) as stream, ZipFile(stream) as archive:
        for item in OBJECTS:
            for family in sorted(set(ARCHIVES)|set(HELD)):
                try:
                    result = investigate(archive,templates,family,item,take_mode)
                except (ClientResponseError,KeyError,OSError,ValueError) as error:
                    result = {'family':family,'item':item,'fetch_failure':f'{type(error).__name__}: {error}'}
                records.append(result)
                atomic_json(OUT/'progress.json',records)
    atomic_json(OUT/'shortlist.json',{'protocol_sha256':image_sha256(OUT/'protocol.json'),'records':records})


def near_pairs(a: list[dict], b: list[dict]) -> list[tuple]:
    accepted = []
    for left in a:
        possible = [(float(np.linalg.norm(left['xyz']-right['xyz'])),right) for right in b]
        for distance,right in possible:
            if distance>MAX_POSITION_DELTA:
                continue
            angle = rotation_angle(left['rotation'],right['rotation'])
            if angle is not None and angle<=MAX_ROTATION_DEG:
                accepted.append((distance,angle,left,right))
    return sorted(accepted,key=lambda x:(x[0],x[1],x[2]['frame'],x[3]['frame']))


def second_frame(world_time: float, sync) -> tuple[int,float]:
    fps,_,_,offset,count = sync
    frame = round((world_time+offset)*fps)
    error = abs(frame/fps-offset-world_time)
    if not 0<=frame<count or error>.017:
        raise ValueError('No synchronized second-camera frame')
    return frame,error


def pair_review() -> None:
    folder = OUT/'paired_review'
    folder.mkdir(exist_ok=False)
    lock = OUT/'shortlist.json'
    records = json.loads(lock.read_text())['records']
    atomic_json(folder/'protocol.json',{
        'screen_sha256':image_sha256(lock),'source':RECORD,
        'fit_families':sorted(ARCHIVES),'held_families':sorted(HELD),
        'scope':'A secondary one-pose diagnostic, with the same locked 7.5 cm and 20 degree constraints. '
                'Catch any phase or grip ambiguity with both synchronized RGB views before target extraction. '
                'Prefer closest world positions. The original two-pose comparison remains the gate.',
        'max_options_per_item_phase':3,'camera_2_match_seconds':.017})
    template = np.load(DESTINATION/'phase_reference_masks.npy')
    trials, progress = [],[]
    with fsspec.open(ARCHIVE,block_size=2**20,cache_type='readahead',timeout=30) as stream, ZipFile(stream) as archive:
        for row in records:
            if not any(v['position_rotation_pairs'] for v in row.get('pose_only',{}).values()):
                continue
            family,item = row['family'],row['item']
            tracks = [profile(Path(receipt['path']).read_bytes(),d) for receipt,d in zip(row['tracks'],row['takes'],strict=True)]
            for track in row['tracks']:
                if image_sha256(Path(track['path']))!=track['sha256']:
                    raise ValueError('A pose receipt disagrees with its bytes')
            clips = {camera:[] for camera in CAMERAS}
            try:
                for camera in CAMERAS:
                    for track,direction in zip(tracks,row['takes'],strict=True):
                        clip = f'{direction}_double_{item}'
                        _,receipt = retain(archive,f'{ROOT}/{family}/{camera}/{clip}.mp4',
                                           OUT/'clips'/f'{camera}_{clip}.mp4',12_000_000,
                                           cached_clip(camera,clip,direction,item))
                        sync = alignment(receipt['path'],template,track['borders'])
                        if not sync:
                            raise ValueError(f'Unable to align {camera} {clip}')
                        clips[camera].append(receipt | {'synchronization':sync})
            except (ClientResponseError,KeyError,OSError,ValueError) as error:
                progress.append({'family':family,'item':item,'failure':str(error)})
                continue
            for phase in PHASES:
                selections = near_pairs(*(poses(t,phase,r['synchronization'])
                                           for t,r in zip(tracks,clips[CAMERAS[0]],strict=True)))
                options = []
                for distance,angle,first,second in selections:
                    frames = (first['frame'],second['frame'])
                    if any(sum(abs(a-b) for a,b in zip(frames,s['frames'][CAMERAS[0]],strict=True))<5
                           for s in options):
                        continue
                    times = [float(t['time'][p['index']]) for t,p in zip(tracks,(first,second),strict=True)]
                    try:
                        opposite = [second_frame(t,c['synchronization'])
                                    for t,c in zip(times,clips[CAMERAS[1]],strict=True)]
                    except ValueError:
                        continue
                    trial = {'id':f'{family}_{item}_{phase}_{len(options)+1}','family':family,'item':item,
                             'phase':phase,'split':row['split'],'takes':row['takes'],'clips':clips,
                             'frames':{CAMERAS[0]:frames,CAMERAS[1]:[f for f,_ in opposite]},
                             'track_samples':[first['index'],second['index']],
                             'world_time_s':times,'secondary_frame_error_s':[e for _,e in opposite],
                             'world_positions_m':[first['xyz'].tolist(),second['xyz'].tolist()],
                             'position_delta_m':distance,'rotation_delta_deg':angle}
                    options.append(trial)
                    if len(options)==3:
                        break
                trials.extend(options)
                progress.append({'family':family,'item':item,'phase':phase,'geometry_pairs':len(selections),
                                 'reviewed_options':len(options)})
            atomic_json(folder/'progress.json',progress)
    w,h = 345,246
    for start in range(0,len(trials),5):
        batch = trials[start:start+5]
        canvas = Image.new('RGB',(4*w,(h+24)*len(batch)),'#eee')
        draw = ImageDraw.Draw(canvas)
        for j,trial in enumerate(batch):
            trial['review_order'] = start+j+1
            for c,camera in enumerate(CAMERAS):
                for side in range(2):
                    x,y = (2*c+side)*w,j*(h+24)
                    path = trial['clips'][camera][side]['path']
                    frame = trial['frames'][camera][side]
                    photo = Image.fromarray(frame_at(path,frame)).crop(THUMB_CROP).resize((w,h))
                    canvas.paste(photo,(x,y+22))
                    label = f'{trial["review_order"]:02d} {trial["family"]} {trial["item"]} {c+1}/{side+1} f{frame}'
                    draw.text((x+3,y+3),label,fill='black')
        path = folder/f'review_{start//5+1:02}.jpg'
        canvas.save(path,quality=95)
        for trial in batch:
            trial['sheet'] = str(path)
            trial['sheet_sha256'] = image_sha256(path)
    atomic_json(folder/'review_manifest.json',{'progress':progress,'trials':trials})


def phase_coverage() -> None:
    source = OUT/'shortlist.json'
    records = []
    for case in json.loads(source.read_text())['records']:
        if 'pose_only' not in case:
            continue
        tracks = []
        for receipt,direction in zip(case['tracks'],case['takes'],strict=True):
            path = Path(receipt['path'])
            if image_sha256(path)!=receipt['sha256']:
                raise ValueError(f'Pose receipt differs from {path}')
            tracks.append(profile(path.read_bytes(),direction))
        results = {phase:crossings(*(poses(t,phase,require_markers=False) for t in tracks))
                   for phase in PHASES}
        records.append({'family':case['family'],'item':case['item'],'split':case['split'],'phases':results})
    atomic_json(OUT/'phase_only_coverage.json',{'source_sha256':image_sha256(source),
        'scope':'Relax only the hand-marker guard as a coverage sensitivity check. Track rows still '
                'use consensus phase, approximate 30 Hz temporal samples and the unchanged world pose '
                'and same-holder motion rules. Association with exclusive grips remains unverified.',
        'records':records})


def crossed_phase_review() -> None:
    source = OUT/'phase_only_coverage.json'
    screened = {(r['family'],r['item']) for r in json.loads(source.read_text())['records']
                if any(v['crosses'] for v in r['phases'].values())}
    records = json.loads((OUT/'shortlist.json').read_text())['records']
    folder = OUT/'crossed_phase_review'
    folder.mkdir(exist_ok=False)
    template = np.load(DESTINATION/'phase_reference_masks.npy')
    output = []
    with fsspec.open(ARCHIVE,block_size=2**20,cache_type='readahead',timeout=30) as stream, ZipFile(stream) as archive:
        for case in records:
            family,item = case['family'],case['item']
            if (family,item) not in screened:
                continue
            tracks = [profile(Path(r['path']).read_bytes(),d)
                      for r,d in zip(case['tracks'],case['takes'],strict=True)]
            row = {'family':family,'item':item,'split':case['split'],'clips':{}}
            take_mode = case.get('take_mode','double')
            try:
                for camera in CAMERAS:
                    row['clips'][camera] = []
                    for direction,track in zip(case['takes'],tracks,strict=True):
                        name = f'{direction}_{take_mode}_{item}'
                        _,receipt = retain(archive,f'{ROOT}/{family}/{camera}/{name}.mp4',
                                           OUT/'clips'/f'{camera}_{name}.mp4',12_000_000,
                                           cached_clip(camera,name,direction,item) if take_mode=='double' else None)
                        sync = alignment(receipt['path'],template,track['borders'])
                        if not sync:
                            raise ValueError(f'Unable to align {camera} {name}')
                        row['clips'][camera].append(receipt | {'sync':sync})
            except (ClientResponseError,KeyError,OSError,ValueError) as error:
                output.append(row | {'failure':str(error)})
                continue
            first,second = (row['clips'][camera] for camera in CAMERAS)
            found = {}
            for phase in PHASES:
                result = crossings(*(poses(t,phase,r['sync'],require_markers=False)
                                     for t,r in zip(tracks,first,strict=True)),limit=5)
                choices = []
                for r in result['shortlist']:
                    views = [[second_frame(float(t['time'][sample]),rec['sync'])[0]
                              for t,sample,rec in zip(tracks,pose,second,strict=True)]
                             for pose in r['track_samples']]
                    choices.append(r | {'views':{CAMERAS[0]:r['frames'],CAMERAS[1]:views}})
                result['shortlist'] = choices
                found[phase] = result
            row['results'] = found
            trials = [(phase,j,r) for phase,v in found.items()
                      for j,r in enumerate(v['shortlist'],1)]
            if trials:
                w,h = 350,226
                sheet = Image.new('RGB',(4*w,(h+22)*2*len(trials)),'white')
                draw = ImageDraw.Draw(sheet)
                for j,(phase,index,r) in enumerate(trials):
                    for cam,camera in enumerate(CAMERAS):
                        for pose in range(2):
                            for side in range(2):
                                x,y = (2*pose+side)*w,(2*j+cam)*(h+22)
                                path = row['clips'][camera][side]['path']
                                frame = r['views'][camera][pose][side]
                                crop = (620,135,1345,590) if cam==0 else (835,175,1500,630)
                                view = Image.fromarray(frame_at(path,frame)).crop(crop).resize((w,h))
                                sheet.paste(view,(x,y+20))
                                label = f'{phase} opt {index} cam {cam+1} pose {pose+1} take {side+1} f{frame}'
                                draw.text((x+4,y+3),label,fill='black')
                path = folder/f'{family}_{item}.jpg'
                sheet.save(path,quality=96)
                row.update(sheet=str(path),sheet_sha256=image_sha256(path))
            output.append(row)
    atomic_json(folder/'review_manifest.json',{'phase_coverage_sha256':image_sha256(source),'records':output})


def dense_crossed_review() -> None:
    source = OUT/'crossed_phase_review/review_manifest.json'
    originals = {(r['family'],r['item']):r for r in json.loads((OUT/'shortlist.json').read_text())['records']}
    folder = OUT/'crossed_phase_review'
    results = []
    for row in json.loads(source.read_text())['records']:
        if row['split']!='held' or not any(r['crosses'] for r in row.get('results',{}).values()):
            continue
        family,item = row['family'],row['item']
        original = originals[family,item]
        tracks = [profile(Path(r['path']).read_bytes(),d) for r,d in zip(original['tracks'],original['takes'],strict=True)]
        first,second = (row['clips'][c] for c in CAMERAS)
        for phase in (name for name,details in row['results'].items() if details['crosses']):
            candidates = crossings(*(poses(t,phase,r['sync'],require_markers=False)
                                     for t,r in zip(tracks,first,strict=True)),limit=1000,frame_spacing=0)
            options = candidates['shortlist']
            if len(options)!=row['results'][phase]['crosses']:
                raise ValueError('The dense review differs from the locked geometry count')
            frame_keys = sorted({(i,f,indices[i]) for r in options
                                 for same_pose,indices in zip(r['frames'],r['track_samples'],strict=True)
                                 for i,f in enumerate(same_pose)})
            w,h = 300,213
            sheet = Image.new('RGB',(4*w,(h+22)*((len(frame_keys)+1)//2)),'white')
            draw = ImageDraw.Draw(sheet)
            for j,(side,frame,index) in enumerate(frame_keys):
                other = second_frame(float(tracks[side]['time'][index]),second[side]['sync'])[0]
                for c,(source_clip,n) in enumerate(((first[side],frame),(second[side],other))):
                    x,y = (2*(j%2)+c)*w,(j//2)*(h+22)
                    crop = (600,120,1330,595) if c==0 else (810,155,1500,635)
                    view = Image.fromarray(frame_at(source_clip['path'],n)).crop(crop).resize((w,h))
                    sheet.paste(view,(x,y+20))
                    draw.text((x+4,y+3),f'take {side+1} f{frame} cam {c+1} f{n}',fill='black')
            suffix = '_all.jpg' if phase=='reach' else f'_{phase}_all.jpg'
            path = folder/f'{family}_{item}{suffix}'
            sheet.save(path,quality=95)
            results.append({'family':family,'item':item,'phase':phase,'options':options,
                            'frame_keys':frame_keys,'sheet':str(path),'sheet_sha256':image_sha256(path)})
    atomic_json(folder/'dense_review.json',{'source_sha256':image_sha256(source),'records':results})


if __name__=='__main__':
    run()

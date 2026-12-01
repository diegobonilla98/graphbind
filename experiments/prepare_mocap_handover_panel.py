"""Use synchronized object poses to shortlist fresh sole-grip RGB frames."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

from aiohttp import ClientResponseError
import fsspec
import numpy as np
from PIL import Image, ImageDraw

from experiments.prepare_genoa_handover import frame_at
from experiments.prepare_physical_handover import ARCHIVE, CROP_HEIGHT, DESTINATION, RECORD, ROOT, bits_for_video
from experiments.prepare_sequential_held_replication import HELD
from graphbind.image_data import atomic_json, image_sha256


OUT = DESTINATION/'mocap_matched_lbox'
CAMERAS = ('Kinect_1','Kinect_2')
OBJECT = 'lbox'
MAX_ROLE_METERS = .14
MIN_DIRECTION_COS = .70
BOUNDARY_FRAMES = 7
HOLD_WINDOW = 22
THUMB_SIZE = (340,240)
THUMB_CROP = (365,55,1365,760)


def track_tables(raw):
    records = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    times = np.array([float(row['Time']) for row in records])
    positions = np.array([[float(row[f'Rigid Body:object:Position:{c}'] or 'nan') for c in 'XYZ'] for row in records])
    rotations = np.array([[float(row[f'Rigid Body:object:Rotation:{c}'] or 'nan') for c in 'XYZW'] for row in records])
    phases = [r['Giver'] if r['Giver']==r['Receiver'] else 'ambiguous' for r in records]
    stage = [np.where(np.array(phases)==name)[0] for name in ('reach','transfer','retreat')]
    if any(not len(i) for i in stage) or np.any(np.diff(times)<=0):
        raise ValueError('Incomplete or unordered tracked phases')
    return times,positions,rotations,phases,(float(times[stage[0][-1]]),float(times[stage[2][0]]))


def alignment(video, templates, borders):
    masks,fps = bits_for_video(video)
    if not len(masks) or abs(fps-30)>.2:
        return None
    mismatch = (masks[:,None]!=templates[None]).mean((2,3))
    phase = mismatch.argmin(1)
    if np.any(np.diff(phase)<0) or mismatch.min(1).max()>.045 or not {0,1,2}<=set(phase.tolist()):
        return None
    reach,retreat = int(np.where(phase==0)[0][-1]),int(np.where(phase==2)[0][0])
    offsets = np.array([reach/fps,retreat/fps])-np.array(borders)
    if abs(offsets[0]-offsets[1])*fps>2.0:
        return None
    return fps,reach,retreat,float(offsets.mean()),len(masks)


def vector_angle(a,b):
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))


def rotation_angle(a,b):
    if not np.isfinite(a+b).all() or min(np.linalg.norm(a),np.linalg.norm(b))<.5:
        return None
    return float(2*np.degrees(np.arccos(np.clip(abs(vector_angle(a,b)),0,1))))


def pick(tables,sync):
    times,xyz,rotations,phases,_ = tables
    fps,reach,retreat,offset,count = sync
    before = range(max(0,reach-HOLD_WINDOW),reach+1)
    after = range(retreat,min(retreat+HOLD_WINDOW+1,count))
    indexes = {f:int(np.argmin(abs(times-(f/fps-offset)))) for f in (*before,*after)}

    def valid(frame,stage):
        i = indexes[frame]
        return phases[i]==stage and np.isfinite(xyz[i]).all() and abs(times[i]+offset-frame/fps)<=.016

    options = []
    for a in range(max(0,reach-BOUNDARY_FRAMES),reach+1):
        if not valid(a,'reach'):
            continue
        for b in range(retreat,min(retreat+BOUNDARY_FRAMES+1,count)):
            if not valid(b,'retreat'):
                continue
            ia,ib = indexes[a],indexes[b]
            move = xyz[ib]-xyz[ia]
            length = float(np.linalg.norm(move))
            if not .005<=length<=MAX_ROLE_METERS:
                continue
            for c in (*range(max(0,a-HOLD_WINDOW),a-2),*range(b+3,min(count,b+HOLD_WINDOW+1))):
                if c not in indexes or not valid(c,'reach' if c<a else 'retreat'):
                    continue
                ic = indexes[c]
                control = xyz[ia]-xyz[ic] if c<a else xyz[ic]-xyz[ib]
                delta = float(np.linalg.norm(control))
                difference = abs(delta-length)
                direction = vector_angle(move,control)
                if difference>max(.018,.30*length) or direction<MIN_DIRECTION_COS:
                    continue
                angle = rotation_angle(rotations[ia],rotations[ib])
                record = {'frames':[a,b,c],'track_samples':[ia,ib,ic],
                          'world_positions_m':xyz[[ia,ib,ic]].tolist(),'role_distance_m':length,
                          'same_holder_distance_m':delta,'displacement_error_m':difference,
                          'cosine':direction,'role_rotation_deg':angle,'motion_on':'giver' if c<a else 'receiver'}
                rank = (length + .5*difference,angle if angle is not None else 181., b-a,a,b,c)
                options.append((rank,record))
    if not options:
        return []
    options.sort(key=lambda x:x[0])
    selected = []
    for _,record in options:
        if all(record['frames'][:2]!=r['frames'][:2] for r in selected):
            selected.append(record)
        if len(selected)==3:
            break
    return selected


def member_bytes(archive, name, limit):
    info = archive.getinfo(name)
    if info.file_size>limit:
        raise ValueError(f'Bounded public archive member exceeds cap: {name}')
    return archive.read(info),f'{info.CRC:08x}'


def sheet(record):
    rows = record['shortlist']
    box = Image.new('RGB',(3*THUMB_SIZE[0],(THUMB_SIZE[1]+28)*len(rows)),'#eee')
    draw = ImageDraw.Draw(box)
    tiles = []
    for j,case in enumerate(rows):
        marks = []
        for i,frame in enumerate(case['frames']):
            x,y = i*THUMB_SIZE[0],j*(THUMB_SIZE[1]+28)
            tile = Image.fromarray(frame_at(record['path'],frame)).crop(THUMB_CROP).resize(THUMB_SIZE)
            box.paste(tile,(x,y+26))
            draw.text((x+3,y+3),f'{record["direction"]} f{frame} {("giver","receiver","motion")[i]}',fill='black')
            marks.append({'frame':frame,'origin':[x,y+26]})
        tiles.append(marks)
    path = OUT/'review'/f'{record["direction"]}.jpg'
    box.save(path,quality=95)
    return {'sheet':str(path),'sheet_sha256':image_sha256(path),'marks':tiles}


def run():
    OUT.mkdir(exist_ok=False)
    for sub in ('clips','track','review'):
        (OUT/sub).mkdir()
    protocol = {'source':RECORD,'archive_md5_as_published':'971b57318f42c8c91fd35cb97f269892','license':'CC BY 4.0',
        'families':sorted(HELD),'object':OBJECT,'cameras':CAMERAS,
        'scope':'Both directions of the previously unevaluated large-box bimanual takes in eight held families. '
                'Shortlist consensus reach/retreat RGB using synchronized 120 Hz world position; no model data '
                'select frames. Visual review must verify sole grips, displacement and the unchanged graph cell. '
                'The phase-label strip is excluded from every model view. Original four sequential box pairs '
                'remain the only possible fit donors.',
        'screen':{'max_role_m':MAX_ROLE_METERS,'direction_cosine':MIN_DIRECTION_COS,'boundary_frames':BOUNDARY_FRAMES,
                  'motion_error_rule':'max(0.018 m, 30% of role displacement)'},
        'graph_pixel_gate':{'unchanged_12x4_item_cell':True,'max_role_px':96,'direction_cosine':.70,
                            'motion_error_rule':'max(16 px, 25% of role displacement)'},
        'screen_max_member_bytes':{'RGB':12_000_000,'pose':2_500_000},
        'raw_rgb_crop':[0,0,1920,CROP_HEIGHT],'review_crop':THUMB_CROP,'review_size':THUMB_SIZE}
    atomic_json(OUT/'protocol.json',protocol)
    templates = np.load(DESTINATION/'phase_reference_masks.npy')
    records = []
    with fsspec.open(ARCHIVE,block_size=2**20,cache_type='readahead',timeout=25) as stream, zipfile.ZipFile(stream) as z:
        for family in HELD:
            for direction in (family,'_'.join(reversed(family.split('_')))):
                rid = {'family':family,'direction':direction,'camera_attempts':[]}
                root = f'{ROOT}/{family}'
                clip_name = f'{direction}_double_{OBJECT}'
                try:
                    member = f'{root}/OptiTrack_Global_Frame/{clip_name}.csv'
                    track,crc = member_bytes(z,member,2_500_000)
                    (OUT/'track'/f'{direction}.csv').write_bytes(track)
                    rid.update(track_member=member,track_sha256=sha256(track).hexdigest(),track_crc=crc)
                    tables = track_tables(track)
                    for camera in CAMERAS:
                        member = f'{root}/{camera}/{clip_name}.mp4'
                        clip,crc = member_bytes(z,member,12_000_000)
                        path = OUT/'clips'/f'{camera}_{direction}.mp4'
                        path.write_bytes(clip)
                        sync = alignment(path,templates,tables[-1])
                        selection = pick(tables,sync) if sync else []
                        rid['camera_attempts'].append({'camera':camera,'synchronized':bool(sync),
                                                       'shortlist_count':len(selection)})
                        if selection:
                            rid.update(path=str(path),camera=camera,member=member,crc=crc,clip_sha256=sha256(clip).hexdigest(),
                                       synchronization=sync,shortlist=selection)
                            rid.update(sheet(rid))
                            break
                except (OSError, ClientResponseError, ValueError, KeyError) as error:
                    rid['failure'] = f'{type(error).__name__}: {error}'
                records.append(rid)
                atomic_json(OUT/'progress.json',records)
    atomic_json(OUT/'shortlist.json',{'protocol_sha256':image_sha256(OUT/'protocol.json'),'records':records})


def expanded_review():
    destination = OUT/'expanded_review'
    destination.mkdir(exist_ok=False)
    source = OUT/'shortlist.json'
    sheets = []
    for row in json.loads(source.read_text())['records']:
        if 'shortlist' not in row:
            continue
        clip = Path(row['path'])
        if image_sha256(clip) != row['clip_sha256']:
            raise ValueError(f'Review source changed: {clip}')
        _, reach, retreat, _, count = row['synchronization']
        frames = [reach - step for step in (18, 15, 12, 9, 6, 3, 0)]
        frames += [retreat + step for step in (0, 3, 6, 9, 12, 15, 18)]
        frames = sorted({frame for frame in frames if 0 <= frame < count})
        tile = (270, 190)
        box = Image.new('RGB', (4 * tile[0], (tile[1] + 22) * ((len(frames) + 3) // 4)), '#eee')
        draw = ImageDraw.Draw(box)
        marks = []
        for i, frame in enumerate(frames):
            x, y = i % 4 * tile[0], i // 4 * (tile[1] + 22)
            view = Image.fromarray(frame_at(clip, frame)).crop(THUMB_CROP).resize(tile)
            box.paste(view, (x, y + 20))
            draw.text((x + 3, y + 3), f'{row["direction"]} f{frame}', fill='black')
            marks.append({'frame': frame, 'origin': [x, y + 20]})
        path = destination/f'{row["direction"]}.jpg'
        box.save(path, quality=96)
        sheets.append({'direction': row['direction'], 'sheet': str(path), 'sheet_sha256': image_sha256(path),
                       'tile': tile, 'marks': marks, 'source_sha256': row['clip_sha256']})
    atomic_json(destination/'sheets.json', {'shortlist_sha256': image_sha256(source), 'sheets': sheets,
        'selection': 'Wider visual sole-grip review before any model scoring. Keep the prior world and pixel motion gates.'})


if __name__=='__main__':
    run()

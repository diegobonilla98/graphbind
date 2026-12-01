"""Review bounded RGB excerpts from the Cornell sequential handover recordings."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import zipfile
from zlib import crc32

import cv2
import fsspec
from PIL import Image, ImageDraw

from experiments.calibrate_relational_target import OUTPUT
from experiments.prepare_genoa_handover import frame_at
from graphbind.image_data import atomic_json, image_sha256


DESTINATION = OUTPUT/'sequential_handover_review'
RECORD = 'https://zenodo.org/records/7895500'
API = 'https://zenodo.org/api/records/7895500/files'
ARCHIVES = {'P07_P08':'0994f8a84190985fe6e038f98b8d8224',
            'P13_P14':'4bc924402c0a2cd32ba8787d956e4291',
            'P19_P20':'1ef2b73605bad0a6c57e988ec9ee1cbf864',
            'P25_P26':'8a4e0820f9fc48b5d52a253f631800ea'}
CAMERA = 'Kinect_1'
TASK = 'unshelving'
MAX_BYTES_PER_VIDEO = 90_000_000
SHEET_SECONDS = tuple(range(0,48,2))
REVIEW_CROP = (440,45,1350,595)


def download(pair, task, destination, *, archive_md5=None):
    if archive_md5 is None:
        archive_md5 = ARCHIVES[pair]
    member = f'{pair}/{CAMERA}/{pair}_multiple_{task}.mp4'
    url = f'{API}/{pair}.zip/content'
    path = destination/'clips'/Path(member).name
    with fsspec.open(url,block_size=2**23,cache_type='readahead',timeout=30) as stream:
        with zipfile.ZipFile(stream) as archive:
            info = archive.getinfo(member)
            if info.file_size>MAX_BYTES_PER_VIDEO or info.compress_size>MAX_BYTES_PER_VIDEO:
                raise ValueError(f'RGB member exceeds bounded review allowance: {member}')
            if path.exists():
                crc = 0
                with path.open('rb') as existing:
                    while block := existing.read(2**23):
                        crc = crc32(block,crc)
                if crc!=info.CRC:
                    raise ValueError(f'Existing review clip differs from ZIP member: {path}')
            else:
                temporary = path.with_suffix('.partial')
                with archive.open(info) as source, temporary.open('xb') as target:
                    while block := source.read(2**23):
                        target.write(block)
                temporary.replace(path)
    if path.stat().st_size!=info.file_size:
        raise ValueError(f'Incomplete RGB member: {member}')
    return {'participant_family':pair,'camera':CAMERA,'task':task,'path':str(path),'archive':url,
            'archive_md5_as_published':archive_md5,'member':member,'zip_crc32':f'{info.CRC:08x}',
            'sha256':image_sha256(path),'size_bytes':info.file_size}


def contact_sheet(clip, destination, times=SHEET_SECONDS, suffix=''):
    video = cv2.VideoCapture(clip['path'])
    fps = video.get(cv2.CAP_PROP_FPS)
    count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if abs(fps-30)>0.1 or count<=round(fps*max(times)):
        raise ValueError(f'Unexpected frame timing {clip["path"]}: {fps} fps / {count} frames')
    canvas = Image.new('RGB',(1500,((len(times)+5)//6)*167),'#ededed')
    draw = ImageDraw.Draw(canvas)
    try:
        for i,t in enumerate(times):
            frame = round(t*fps)
            video.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,image = video.read()
            if not ok or int(video.get(cv2.CAP_PROP_POS_FRAMES))!=frame+1 or image.shape!=(1080,1920,3):
                raise ValueError(f'Failed to read original frame {frame}: {clip["path"]}')
            thumb = cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),(250,140),interpolation=cv2.INTER_AREA)
            x,y = i%6*250,i//6*167
            canvas.paste(Image.fromarray(thumb),(x,y+20))
            draw.text((x+4,y+3),f'{clip["participant_family"]}: {t}s / frame {frame}',fill='#111111')
    finally:
        video.release()
    path = destination/f'{clip["participant_family"]}{suffix}.jpg'
    canvas.save(path,quality=94)
    return clip | {'fps':fps,'frame_count':count,'review_sheet':str(path),'review_sheet_sha256':image_sha256(path)}


def run(destination=DESTINATION, task=TASK, *, resume=False):
    destination.mkdir(exist_ok=resume)
    (destination/'clips').mkdir(exist_ok=resume)
    protocol = {'source':RECORD,'license':'CC BY 4.0','archive_md5_as_published':ARCHIVES,'camera':CAMERA,'task':task,
                'sheet_times_seconds':SHEET_SECONDS,'max_member_bytes':MAX_BYTES_PER_VIDEO,
                'scope':'Inspect four evenly spaced original participant pairs for continuous RGB handovers '
                        'with usable pre- and post-transfer same-holder motion. Read the chosen archive members '
                        'by HTTP range and record a local digest. Thumbnail timing is for review only. '
                        'The participant names match the earlier Cornell archive and are treated as potentially '
                        'the same families. This is data feasibility, before scoring any activation.'}
    lock = destination/'protocol.json'
    if resume and (json.loads(lock.read_text())!=json.loads(json.dumps(protocol)) or
                   (destination/'clip_provenance.json').exists()):
        raise ValueError('Shelving resume requires the original protocol and an incomplete review')
    if not resume:
        atomic_json(lock,protocol)
    pairs = tuple(ARCHIVES)
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = [contact_sheet(clip,destination) for clip in pool.map(download,pairs,[task]*len(pairs),
                                                                        [destination]*len(pairs))]
    result = {'protocol_sha256':sha256((destination/'protocol.json').read_bytes()).hexdigest(),'records':records}
    atomic_json(destination/'clip_provenance.json',result)
    return result


def zoom_review(destination=DESTINATION):
    marker_path = destination/'candidate_transfers.json'
    marked = json.loads(marker_path.read_text())
    receipts = json.loads((destination/'clip_provenance.json').read_text())['records']
    directory = destination/'box_review'
    directory.mkdir(exist_ok=False)
    rows = []
    for clip in receipts:
        family = clip['participant_family']
        middle = marked[family]
        frames = range(middle-40,middle+41,5)
        canvas = Image.new('RGB',(1440,4*166),'#ededed')
        draw = ImageDraw.Draw(canvas)
        if image_sha256(Path(clip['path']))!=clip['sha256']:
            raise ValueError(f'Unexpected RGB clip bytes for {family}')
        for index,frame in enumerate(frames):
            x,y = index%6*240,index//6*166
            data = frame_at(clip['path'],frame)
            photo = Image.fromarray(data).crop(REVIEW_CROP).resize((240,145))
            canvas.paste(photo,(x,y+19))
            draw.text((x+4,y+3),f'{family} source frame {frame}',fill='#111111')
        path = directory/f'{family}.jpg'
        canvas.save(path,quality=95)
        rows.append(clip | {'review_frames':list(frames),'review_crop_box':REVIEW_CROP,
                            'zoom_sheet':str(path),'zoom_sha256':image_sha256(path)})
    atomic_json(directory/'manifest.json',{'target':'large cardboard box in each selected video. '
        'Both grip states and flanking motion use the '
        'same source take and camera. Coarse review images choose candidate times only. No activation scoring.',
        'candidate_list_sha256':image_sha256(marker_path),'records':rows})


def later_shelving_review():
    destination = DESTINATION/'shelving'
    directory = destination/'later_review'
    directory.mkdir(exist_ok=False)
    receipts = json.loads((destination/'clip_provenance.json').read_text())['records']
    sheets = []
    for clip in receipts:
        if image_sha256(Path(clip['path']))!=clip['sha256']:
            raise ValueError(f'Unexpected changed shelf clip: {clip["path"]}')
        for start in (48,96,144):
            times = [t for t in range(start,start+48,2) if t*clip['fps']<clip['frame_count']]
            if times:
                sheets.append(contact_sheet(clip,directory,times,f'_{start}s') | {'times_seconds':times})
    atomic_json(directory/'manifest.json',{'scope':'Review later in the same locked source videos for the '
        'large cardboard box that visually remained beside the table during the initial 46 seconds.', 'sheets':sheets})


if __name__=='__main__':
    print(json.dumps(run(),indent=2))

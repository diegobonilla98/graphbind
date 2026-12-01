"""Lock and review reciprocal RGB recordings from the independent Genoa handover study."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

import cv2
from PIL import Image, ImageDraw

from experiments.calibrate_relational_target import OUTPUT
from graphbind.image_data import atomic_json

DESTINATION = OUTPUT/'genoa_handover'
DATASET = 'https://data.mendeley.com/datasets/cyr9gmhspy/3'
CATALOG = 'https://data.mendeley.com/public-api/datasets/cyr9gmhspy/'
HEADERS = {'User-Agent':'GraphBind research','Accept':'application/json'}
ITEMS = {6:'blue pillow',7:'red stick',8:'green mug'}
PATTERN = re.compile(r'(volunteer_\d+_volunteer_\d+) (\d+)\.m4v',re.IGNORECASE)


def read_url(url: str, limit: int) -> bytes:
    with urlopen(Request(url,headers=HEADERS),timeout=20) as response:
        data = response.read(limit+1)
    if len(data)>limit:
        raise ValueError('Source response exceeds the declared byte bound')
    return data


def catalog() -> list[dict]:
    source = json.loads(read_url(CATALOG,6_000_000))
    if int(source['version'])!=3 or source['doi']['id']!='10.17632/cyr9gmhspy.3':
        raise ValueError('Genoa source version changed')
    matching = []
    for record in source['files']:
        match = PATTERN.fullmatch(record['filename'])
        if match is None:
            continue
        family,configuration = match[1].lower(),int(match[2])
        base = configuration if configuration<17 else configuration-16
        if base in ITEMS:
            content = record['content_details']
            matching.append({'family':family,'configuration':configuration,'item':ITEMS[base],
                             'name':record['filename'],'url':content['download_url'],
                             'size':content['size'],'sha256':content['sha256_hash']})
    if len(matching)!=54 or len({r['family'] for r in matching})!=9:
        raise ValueError('Expected both transfer directions for each of three items in nine participant pairs')
    return sorted(matching,key=lambda row:(row['family'],row['configuration']))


def download(record: dict) -> dict:
    path = DESTINATION/'clips'/record['name']
    if not path.exists():
        data = read_url(record['url'],record['size'])
        if len(data)!=record['size'] or sha256(data).hexdigest()!=record['sha256']:
            raise ValueError(f'RGB source checksum mismatch for {path.name}')
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest()!=record['sha256']:
        raise ValueError(f'Cached RGB source checksum mismatch for {path.name}')
    video = cv2.VideoCapture(str(path))
    count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS)
    video.release()
    if min(count,width,height,fps)<=0:
        raise ValueError(f'Cannot decode the pinned RGB clip {path.name}')
    return record | {'path':str(path),'frames':count,'size_px':[width,height],'fps':fps}


def frame_at(path: str | Path, frame: int):
    video = cv2.VideoCapture(str(path))
    video.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,bgr = video.read()
    position = int(video.get(cv2.CAP_PROP_POS_FRAMES))
    video.release()
    if not ok or position!=frame+1:
        raise ValueError(f'Invalid frame {frame} in {path}')
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


def sheet(rows: list[dict], output: Path) -> None:
    width,height = 205,167
    canvas = Image.new('RGB',(6*width,len(rows)*height),'#e8ecee')
    draw = ImageDraw.Draw(canvas)
    for y,row in enumerate(rows):
        frames = sorted({round((row['frames']-1)*i/5) for i in range(6)})
        for x,frame in enumerate(frames):
            img = Image.fromarray(frame_at(row['path'],frame))
            img.thumbnail((width,height-24))
            canvas.paste(img,(x*width,y*height+24))
            draw.text((x*width+3,y*height+4),f'{row["configuration"]} {row["item"]} frame {frame}',fill='#171819')
    canvas.save(output,quality=91)


def run() -> None:
    DESTINATION.mkdir(exist_ok=True)
    (DESTINATION/'clips').mkdir(exist_ok=True)
    records = catalog()
    atomic_json(DESTINATION/'source_catalog.json',{'dataset':DATASET,'license':'CC BY 4.0','records':records})
    with ThreadPoolExecutor(max_workers=6) as workers:
        clips = list(workers.map(download,records))
    atomic_json(DESTINATION/'clip_provenance.json',{'dataset':DATASET,'records':clips})
    groups = defaultdict(list)
    for row in clips:
        groups[row['family']].append(row)
    for family,rows in groups.items():
        sheet(rows,DESTINATION/f'{family}_review.jpg')


if __name__=='__main__':
    run()

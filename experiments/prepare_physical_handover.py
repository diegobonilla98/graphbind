"""Prepare a bounded physical handover intervention from public RGB archive members."""
from hashlib import sha256
from pathlib import Path
import zipfile

import cv2
import fsspec
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from experiments.calibrate_relational_target import OUTPUT
from graphbind.image_data import atomic_json, image_sha256

DESTINATION = OUTPUT/'physical_handover'
RECORD = 'https://zenodo.org/records/7767535'
ARCHIVE = 'https://zenodo.org/api/records/7767535/files/Bimanual%20Handovers%20Dataset.zip/content'
ROOT = 'Bimanual Handovers Dataset'
OBJECTS = ('plushtoy','cardboard','laptop')
CAMERAS = ('Kinect_1','Kinect_2')
PHASES = ('reach','transfer','retreat')
CROP_HEIGHT = 990
LABEL_REGION = (1028,1074,866,1066)


def labels(frames):
    y0,y1,x0,x1 = LABEL_REGION
    return np.array([f[y0:y1,x0:x1].mean(2)<100 for f in frames])


def bits_for_video(path):
    cap = cv2.VideoCapture(str(path))
    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    features = []
    while True:
        valid, frame = cap.read()
        if not valid:
            break
        if frame.shape != (1080, 1920, 3):
            raise ValueError(f'Unexpected RGB resolution in {path}')
        features.append(labels([frame])[0])
    cap.release()
    return np.array(features),frame_rate


def locate_states(masks,templates):
    if not len(masks):
        return None,'video_decode_failed'
    errors = (masks[:,None]!=templates[None]).mean((2,3))
    decoded = errors.argmin(1)
    if errors.min(1).max()>.045 or np.any(np.diff(decoded)<0) or decoded[0]!=0 or decoded[-1]!=2:
        return None,'overlay_sequence_unrecognized'
    before = int(np.where(decoded==0)[0][-1])
    after = int(np.where(decoded==2)[0][0])
    for pad in (3,2,1,0):
        start,end = before-pad,after+pad
        gap = end-start
        if start-gap>=0 and end+gap<len(decoded):
            return {'frames':[start-gap,start,end,end+gap], 'gap_frames':gap, 'pad':pad,
                    'reach_end':before, 'retreat_start':after,'overlay_max_error':float(errors.min(1).max())},None
    return None,'insufficient_same_holder_flanks'


def fetched(archive,name,destination):
    info = archive.getinfo(name)
    blob = archive.read(info)
    destination.write_bytes(blob)
    return {'archive_member':name,'zip_crc32':format(info.CRC,'08x'),'sha256':sha256(blob).hexdigest(),
            'bytes':len(blob)}


def candidate(archive,root,pair,direction,item,camera,templates):
    label = f'{direction}_double_{item}'
    path = root/'clips'/f'{camera}_{label}.mp4'
    receipt = fetched(archive,f'{ROOT}/{pair}/{camera}/{label}.mp4',path)
    masks,fps = bits_for_video(path)
    frame_info,error = locate_states(masks,templates)
    record = receipt | {'family':pair,'block':f'{pair}_{item}','direction':direction,'object':item,
                        'camera':camera,'path':str(path),'frame_rate':fps,'frame_count':len(masks)}
    if error:
        return record | {'status':error}
    return record | frame_info | {'status':'candidate'}


def images_for(clip,destination):
    cap = cv2.VideoCapture(clip['path'])
    output = []
    for i in clip['frames']:
        cap.set(cv2.CAP_PROP_POS_FRAMES,i)
        valid,bgr = cap.read()
        if not valid or int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=i+1:
            raise ValueError(f'Could not decode exact held frame {i} of {clip["path"]}')
        rgb = bgr[:CROP_HEIGHT,:,::-1]
        path = destination/f'{Path(clip["path"]).stem}_f{i:03}.png'
        Image.fromarray(rgb).save(path)
        output.append({'frame':i,'path':str(path),'sha256':image_sha256(path)})
    cap.release()
    return output


def review_sheets(clips):
    for offset in range(0,len(clips),6):
        sheet = Image.new('RGB',(1400,1180),'white')
        captions = ImageDraw.Draw(sheet)
        for i,clip in enumerate(clips[offset:offset+6]):
            y = i*195
            titles = ('before repeat','before primary','after primary','after repeat')
            for j,(item,title) in enumerate(zip(clip['images'],titles,strict=True)):
                x = 350*j
                with Image.open(item['path']) as image:
                    small = ImageOps.contain(image,(346,170))
                sheet.paste(small,(x+2,y+24))
                text = f'{offset+i+1:02} {clip["direction"]} {clip["object"]} {clip["camera"]}' if j==0 else title
                captions.text((x+5,y+4),f'{text} f{item["frame"]}',fill='black')
        sheet.save(DESTINATION/f'review_{offset//6+1:02}.jpg',quality=94)


def prepare():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    (DESTINATION/'clips').mkdir()
    (DESTINATION/'frames').mkdir()
    protocol = {'source':RECORD,'archive':ARCHIVE,'archive_record_md5':'971b57318f42c8c91fd35cb97f269892',
        'credit':'Alap Kshirsagar, Raphael Fortuna, Zhiming Xie, Guy Hoffman (2023)',
        'license':'CC BY 4.0','object_scope':OBJECTS,'camera_priority':CAMERAS,
        'model_input_crop':[0,0,1920,CROP_HEIGHT],'annotation_region':LABEL_REGION,
        'scope':'Sample fixed archive members only. The bottom phase label is used for frame selection and removed '
                'with the same crop for every model image. Retain one camera per participant-pair and object block. '
                'Both directions must provide a handoff and an equal-time same-holder comparison on each side.'}
    atomic_json(DESTINATION/'protocol.json',protocol)
    attempts, clips = [],[]
    with fsspec.open(ARCHIVE,block_size=2**19,cache_type='readahead') as stream, zipfile.ZipFile(stream) as archive:
        path = DESTINATION/'clips'/'phase_reference.mp4'
        proof = fetched(archive,f'{ROOT}/P07_P08/Kinect_1/P07_P08_double_plushtoy.mp4',path)
        reference,fps = bits_for_video(path)
        templates = reference[[0,27,45]]
        np.save(DESTINATION/'phase_reference_masks.npy',templates)
        atomic_json(DESTINATION/'phase_reference.json',proof | {'frames':[0,27,45],'phases':PHASES,'fps':fps})
        for first in range(7,30,2):
            pair = f'P{first:02}_P{first+1:02}'
            backward = '_'.join(reversed(pair.split('_')))
            for item in OBJECTS:
                for camera in CAMERAS:
                    batch = [candidate(archive,DESTINATION,pair,direction,item,camera,templates)
                             for direction in (pair,backward)]
                    attempts.extend(batch)
                    if all(r['status']=='candidate' for r in batch):
                        for clip in batch:
                            clip['images'] = images_for(clip,DESTINATION/'frames')
                        clips.extend(batch)
                        break
                atomic_json(DESTINATION/'progress.json',{'last_block':f'{pair}_{item}',
                    'attempts':attempts,'candidate_clips':clips})
    review_sheets(clips)
    result = protocol | {'attempts':attempts,'candidate_clips':clips}
    atomic_json(DESTINATION/'preparation.json',result)
    return result


if __name__=='__main__':
    result = prepare()
    print(f'{len(result["candidate_clips"])} clips prepared for grip review')

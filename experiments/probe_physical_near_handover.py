"""Test the wide-handoff activation direction on closely matched toy positions."""
import json
import time

import cv2
from PIL import Image
import torch

from experiments.calibrate_relational_target import SEED
from experiments.prepare_physical_handover import CROP_HEIGHT
from experiments.probe_physical_handover import DESTINATION as WIDE
from experiments.probe_physical_handover import extract, grams, locked_clips, normalized_gram
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_evaluation import family_interval

DESTINATION = WIDE/'near_position'


def frames_for(protocol):
    candidates = {clip['direction']:clip for clip in locked_clips() if clip['object']=='plushtoy'}
    rows = []
    for trial in protocol['trials']:
        clip = candidates[trial['direction']]
        cap = cv2.VideoCapture(clip['path'])
        for frame_no, holder, center in zip(trial['frames'],trial['holders'],trial['object_centers'],strict=True):
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame_no)
            ok,frame = cap.read()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=frame_no+1:
                raise ValueError(f'Could not decode selected frame {frame_no} in {clip["direction"]}')
            path = DESTINATION/f'{clip["direction"]}_f{frame_no:03}.png'
            Image.fromarray(frame[:CROP_HEIGHT,:,::-1]).save(path)
            rows.append({'path':str(path),'sha256':image_sha256(path),'frame':frame_no,'family':clip['family'],
                         'direction':clip['direction'],'holder':holder,'object_position':[5,1],
                         'centroid':center})
        cap.release()
    return rows


def score(name, wide, near, train_rows, held_rows):
    channels = grams(torch.cat((wide,near)))
    results = []
    for i,(before,after) in enumerate(zip(held_rows[::2],held_rows[1::2],strict=True)):
        train = torch.tensor([j for j,row in enumerate(train_rows) if row['family']!=before['family']])
        gram = normalized_gram(channels,train)
        pos = [j for j in train.tolist() if train_rows[j]['holder']=='right']
        neg = [j for j in train.tolist() if train_rows[j]['holder']=='left']
        direction = gram[:,pos].mean(1)-gram[:,neg].mean(1)
        a = len(train_rows)+i*2
        sign = 1 if after['holder']=='right' else -1
        margin = float(direction[a+1]-direction[a])*sign
        results.append({'family':before['family'],'direction':before['direction'],'signed_margin':margin,
                        'correct':.5 if margin==0 else float(margin>0),'total':1})
    return {'target':name,'assignment_accuracy':family_interval(results,'correct','total',SEED,10000),
            'cases':results}


def run():
    DESTINATION.mkdir(exist_ok=False)
    started = time.monotonic()
    lock = json.loads((WIDE/'near_position_lock.json').read_text())
    rows = frames_for(lock)
    training = json.loads((WIDE/'analysis_protocol.json').read_text())['rows']
    wide = torch.load(WIDE/'frozen_targets.pt',map_location='cpu',weights_only=True)
    atomic_json(DESTINATION/'protocol.json',lock | {'rows':rows})
    tensors = extract(rows,DESTINATION/'state.json')
    torch.cuda.empty_cache()
    torch.save(tensors,DESTINATION/'frozen_targets.pt')
    results = {name:score(name,values,tensors[name],training,rows) for name,values in wide.items()
               if name!='object_grid_geometry'}
    coordinate_scores = []
    for before,after in zip(rows[::2],rows[1::2],strict=True):
        dx = after['centroid'][0]-before['centroid'][0]
        sign = 1 if after['holder']=='right' else -1
        coordinate_scores.append({'family':before['family'],'direction':before['direction'],'dx':dx,'total':1,
                                  'correct':.5 if dx==0 else float(dx*sign>0)})
    output = {'results':results,'horizontal_geometry':family_interval(coordinate_scores,'correct','total',SEED,10000),
              'geometry_cases':coordinate_scores,'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',output)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return output


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps(run(),indent=2))

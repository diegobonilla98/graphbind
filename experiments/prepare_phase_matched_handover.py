"""Propose same-phase opposing holds at closely matched image positions for visual review."""
from collections import defaultdict
import json
from math import dist
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from experiments.prepare_physical_handover import CROP_HEIGHT, DESTINATION as WIDE
from graphbind.image_data import atomic_json

DESTINATION = WIDE/'phase_position_matched'
ROI = (580,195,1280,600)
OFFSETS = range(2,21)
MAX_DISTANCE = 75.
PROPOSALS = 4


def toy_center(frame):
    x1,y1,x2,y2 = ROI
    roi = frame[y1:y2,x1:x2]
    hue,saturation,value = cv2.split(cv2.cvtColor(roi,cv2.COLOR_BGR2HSV))
    toy = ((hue>=24)&(hue<=49)&(saturation>=34)&(value>=179)).astype(np.uint8)
    toy = cv2.morphologyEx(toy,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
    count,_,stats,centers = cv2.connectedComponentsWithStats(toy)
    if count<2:
        return None
    largest = 1+int(stats[1:,cv2.CC_STAT_AREA].argmax())
    area = int(stats[largest,cv2.CC_STAT_AREA])
    left,top,width,height = stats[largest,:4]
    if not 2400<=area<=22000 or left==0 or top==0 or left+width>=x2-x1 or top+height>=y2-y1:
        return None
    x,y = centers[largest]
    return {'center':[float(x+x1),float(y+y1)],'mask_area':area}


def scan(clip):
    cap = cv2.VideoCapture(clip['path'])
    points = {'before':[],'after':[]}
    for phase in points:
        anchor = clip['reach_end'] if phase=='before' else clip['retreat_start']
        direction = -1 if phase=='before' else 1
        for offset in OFFSETS:
            frame_index = anchor+direction*offset
            if not 0<=frame_index<clip['frame_count']:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index)
            ok,frame = cap.read()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=frame_index+1:
                raise ValueError(f'Unable to decode exact frame {frame_index} from {clip["path"]}')
            point = toy_center(frame)
            if point is not None:
                points[phase].append(point | {'video':clip['path'],'frame':frame_index,'direction':clip['direction'],
                                              'camera':clip['camera'],'offset':offset})
    cap.release()
    return points


def common_positions(first,second,limit=MAX_DISTANCE,count=PROPOSALS):
    ranked = sorted((dist(a['center'],b['center']),i,j) for i,a in enumerate(first) for j,b in enumerate(second))
    kept = []
    for distance,i,j in ranked:
        if distance>limit or len(kept)>=count:
            break
        a,b = first[i],second[j]
        if any(abs(a['frame']-first[p]['frame'])<3 and abs(b['frame']-second[q]['frame'])<3 for _,p,q in kept):
            continue
        kept.append((distance,i,j))
    return [{'distance_px':gap,'frames':[first[i],second[j]]} for gap,i,j in kept]


def preview(point):
    cap = cv2.VideoCapture(point['video'])
    cap.set(cv2.CAP_PROP_POS_FRAMES,point['frame'])
    ok,frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f'Unable to extract review frame from {point["video"]}')
    x,y = map(round,point['center'])
    crop = Image.fromarray(frame[max(0,y-130):min(CROP_HEIGHT,y+260),max(0,x-450):x+450,::-1])
    image = ImageOps.contain(crop,(580,260))
    return image


def review_sheets(family,candidates,destination=DESTINATION):
    sheet = Image.new('RGB',(1200,285*len(candidates)),'white')
    caption = ImageDraw.Draw(sheet)
    for i,pair in enumerate(candidates):
        for j,point in enumerate(pair['frames']):
            x,y = 600*j,285*i
            sheet.paste(preview(point),(x+5,y+20))
            caption.text((x+5,y+2),f'{pair["id"]}  {point["direction"]} f{point["frame"]}  '
                         f'{pair["distance_px"]:.1f}px',fill='black')
    sheet.save(destination/f'{family}.jpg',quality=95)


def run():
    DESTINATION.mkdir(exist_ok=False)
    qualified = json.loads((WIDE/'preparation.json').read_text())['candidate_clips']
    by_family = defaultdict(list)
    for item in qualified:
        if item['object']=='plushtoy':
            by_family[item['family']].append(item)
    proposals = []
    for family,blocks in sorted(by_family.items()):
        if len(blocks)!=2 or blocks[0]['camera']!=blocks[1]['camera']:
            raise ValueError('Each source family needs two reciprocal clips from the same camera')
        a,b = map(scan,blocks)
        family_pairs = []
        for phase in ('before','after'):
            for i,matched in enumerate(common_positions(a[phase],b[phase])):
                family_pairs.append(matched | {'family':family,'phase':phase,'id':f'{family}_{phase}_{i+1}'})
        if family_pairs:
            review_sheets(family,family_pairs)
        proposals.extend(family_pairs)
    output = {'roi':ROI,'max_distance_px':MAX_DISTANCE,'source_pair_count':len(by_family),'proposals':proposals,
        'scope':'Only reciprocal plush-toy source clips in the existing bounded archive selection. Before samples are '
                'from both nominal reach phases, after samples from both nominal retreat phases. Match bright toy '
                'centroids with a fixed mask. Human review must verify the toy and exact opposing sole holders. '
                'No model feature has been computed at proposal time.'}
    atomic_json(DESTINATION/'proposals.json',output)
    return output


def early_reach_review():
    """Re-propose pairs farther from the dual-contact window before seeing any activations."""
    destination = DESTINATION/'early_reach_review'
    destination.mkdir(exist_ok=False)
    qualified = json.loads((WIDE/'preparation.json').read_text())['candidate_clips']
    sources = defaultdict(list)
    for clip in qualified:
        if clip['object']=='plushtoy':
            sources[clip['family']].append(clip)
    comparisons = []
    for family,clips in sorted(sources.items()):
        samples = [[v for v in scan(clip)['before'] if v['offset']>=7] for clip in clips]
        candidates = [row | {'family':family,'phase':'before','id':f'{family}_early_{i+1}'}
                      for i,row in enumerate(common_positions(*samples,limit=110.,count=3))]
        if candidates:
            review_sheets(family,candidates,destination)
        comparisons.extend(candidates)
    result = {'scope':'Early reach offset of at least seven frames and geometric distance at most 110 pixels. '
              'Added after close candidates often displayed both hands. Human review checks support and separation. '
              'No feature scoring precedes acceptance.','proposals':comparisons}
    atomic_json(destination/'proposals.json',result)
    return result


if __name__=='__main__':
    p = run()
    print(f'{len(p["proposals"])} candidate matches for review')

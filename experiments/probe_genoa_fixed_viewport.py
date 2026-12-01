"""Measure the effect of a fixed common crop on the same Genoa holder frames."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from experiments.probe_genoa_handover import OUT as ORIGINAL, QUESTION, ci, compare_targets, extract, graph_for, paired_geometry
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_features import NativeFeatureContract

DESTINATION = ORIGINAL.parent/'fixed_viewport'
CROP = (365,146,1117,590)


def prepare(protocol: dict) -> list[dict]:
    rows = []
    first_x,first_y,last_x,last_y = CROP
    width,height = last_x-first_x,last_y-first_y
    for row in protocol['rows']:
        path = Path(row['path'])
        if image_sha256(path)!=row['sha256']:
            raise ValueError(f'Original full-frame export changed {path}')
        out = DESTINATION/'frames'/path.name
        with Image.open(path) as photo:
            expected = np.asarray(photo)[first_y:last_y,first_x:last_x]
            photo.crop(CROP).save(out)
        with Image.open(out) as photo:
            if photo.size!=(width,height) or not np.array_equal(expected,np.asarray(photo)):
                raise ValueError(f'Fixed viewport for {out} contains transformed or padded RGB pixels')
        x,y = row['center_px'][0]-first_x,row['center_px'][1]-first_y
        if not 0<=x<width or not 0<=y<height:
            raise ValueError(f'Fixed viewport loses the mug on {out}')
        cell = (int(12*x/width),int(4*y/height))
        graph = canonical_graph_json(graph_for(row['holder'],cell))
        rows.append(row | {'original_sha256':row['sha256'],'path':str(out),'sha256':image_sha256(out),
                           'graph_cell':cell,'graph':graph,'size_px':[width,height],'center_px':[x,y]})
    return rows


def run() -> dict:
    DESTINATION.mkdir(exist_ok=False)
    (DESTINATION/'frames').mkdir()
    started = time.monotonic()
    protocol_path = ORIGINAL/'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    rows = prepare(protocol)
    near = {tuple(r) for r in protocol['near_location_keys']}
    geometry = paired_geometry(rows,32)
    crop_near = {(g['family'],g['phase']) for g in geometry if g['same_location'] and g['near']}
    protocol = {'crop':CROP,'full_frame_protocol_sha256':sha256(protocol_path.read_bytes()).hexdigest(),
                'scope':'A diagnostic selected after the full-frame analysis: keep the same physical photos and '
                        'one identical viewport in source-pixel coordinates for every family and phase. Apply the '
                        'unchanged frozen model and activation contracts on these different input images.',
                'native_contract':NativeFeatureContract().fingerprint(),'rows':rows,'geometry':geometry,
                'original_near_pairs':sorted(near),'same_crop_location_near_pairs':sorted(crop_near & near)}
    atomic_json(DESTINATION/'protocol.json',protocol)
    targets,choices,proofs = extract(rows,DESTINATION/'state.json')
    torch.save({'image_sha256':[r['sha256'] for r in rows],**targets},DESTINATION/'targets.pt')
    atomic_json(DESTINATION/'raw_prefill_proof.json',proofs)
    atomic_json(DESTINATION/'actor_choices.json',{'question':QUESTION,'summary':ci(choices,'correct'),'records':choices})
    original = json.loads((ORIGINAL/'actor_choices.json').read_text())['records']
    contrast = []
    for new,old in zip(choices,original,strict=True):
        keys = ('family','phase','holder')
        if any(new[k]!=old[k] for k in keys):
            raise ValueError('The fixed viewport changes one of the original image comparisons')
        contrast.append({'family':new['family'],'change':new['correct']-old['correct'],'total':1})
    result = {'scores':compare_targets(rows,targets,crop_near & near),'actor_choices':ci(choices,'correct'),
              'actor_choice_delta':ci(contrast,'change'),'near_pairs':len(crop_near & near),'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({key:result[key] for key in ('actor_choices','actor_choice_delta','near_pairs')},indent=2))

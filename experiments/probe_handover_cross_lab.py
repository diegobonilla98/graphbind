"""Freeze Genoa actor corrections and score the predeclared Cornell holdout."""
from hashlib import sha256
import json
from pathlib import Path

import torch

from experiments.calibrate_relational_target import OUTPUT as RUNS
from experiments.probe_genoa_anchored_decoder import AnchoredPanel, CONTRACT, OUTPUT, summary
from experiments.probe_genoa_location_residual import MUG, PILLOW, load
from experiments.probe_phase_matched_handover import ci
from graphbind.image_data import atomic_json, image_sha256
from graphbind.schema import SceneGraph
from experiments.probe_physical_handover import symbol_views

DESTINATION = OUTPUT/'cross_lab'
LOCK = OUTPUT/'cross_lab_precommit.json'
CORNELL = RUNS/'physical_handover/phase_position_matched'


def read_lock() -> dict:
    result = json.loads(LOCK.read_text())
    for filename,digest in result['inputs'].items():
        if sha256((RUNS/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Cross-lab input changed after it was locked: {filename}')
    return result


def genoese() -> tuple[dict,dict,set[str],set[str]]:
    panels = {name:load(path) for name,path in [('mug',MUG),('pillow',PILLOW)]}
    rows = [r | {'position':f'{name}:{r["position"]}'} for name,panel in panels.items() for r in panel[0]]
    near = {(family,f'{name}:{phase}') for name,panel in panels.items() for family,phase in panel[2]}
    data = torch.cat([panel[1]['native_full'] for panel in panels.values()])
    selected = [i for i,r in enumerate(rows) if (r['family'],r['position']) in near]
    if len(selected)!=26 or len(rows)!=72 or len({r['sha256'] for r in rows})!=72:
        raise ValueError('The locked Genoa training cohorts changed')
    fits,templates = {},{}
    for name,idx in [('genoese_near',selected),('genoese_all',list(range(len(rows))))]:
        panel = AnchoredPanel([rows[i] for i in idx],data[idx])
        template, fit = panel.fit(panel.groups)
        fits[name] = fit | {'train_images':len(idx),'sha256':[rows[i]['sha256'] for i in idx]}
        templates[name] = template.cpu()
        panel.signed_blind_residual.cache_clear()
    return fits,templates,{r['family'] for r in rows},{r['sha256'] for r in rows}


def cornell(lock: dict) -> dict:
    original = json.loads((CORNELL/'analysis/protocol.json').read_text())['rows']
    replay = json.loads((CORNELL/'shared_viewport_residual.json').read_text())['rows']
    placebos = json.loads((CORNELL/'viewport_placebo/protocol.json').read_text())['placebos']
    frozen = torch.load(CORNELL/'analysis/targets.pt',map_location='cpu',weights_only=True)['native_full']
    frozen_cross = torch.load(CORNELL/'viewport_placebo/targets.pt',map_location='cpu',weights_only=True)['native_full']
    provenance = [*original,*placebos]
    if (len(frozen)!=len(original) or len(frozen_cross)!=len(placebos)
            or len({r['sha256'] for r in provenance})!=len(provenance)):
        raise ValueError('The Cornell activation bank does not match its original and replay manifests')
    bank = {r['sha256']:i for i,r in enumerate(provenance)}
    values = torch.cat((frozen,frozen_cross))
    raw_locked = lock['held_cornell']['raw_images']
    raw_rows = [original[bank[r['sha256']]] for r in raw_locked]
    for row,expected in zip(raw_rows,raw_locked,strict=True):
        if (row['condition']!='physical' or row['family']!=expected['family'] or row['holder']!=expected['holder']):
            raise ValueError('An original Cornell frame disagrees with the lock')
    replay_locked = lock['held_cornell']['common_viewport_same_graph_location_pairs']
    lookup = {r['sha256']:r for r in replay}
    replay_rows = []
    for pair in replay_locked:
        left,right = (lookup[pair['hashes'][side]] for side in ('left','right'))
        for side,row in zip(('left','right'),(left,right),strict=True):
            if (row['family']!=pair['family'] or row['position']!=pair['position'] or row['holder']!=side
                    or row['viewport_holder_tag']!=pair['viewport']):
                raise ValueError('A common-viewport row disagrees with the locked comparison')
        if (left['crop_origin']!=right['crop_origin'] or left['location_cell']!=right['location_cell']
                or any(left[k]!=right[k] for k in ('pixel_size','phase'))):
            raise ValueError('The common-viewport contrast must preserve viewport, timeline phase and location')
        a,b = (symbol_views(SceneGraph.model_validate_json(row['graph'])) for row in (left,right))
        if a['actor_blind']!=b['actor_blind'] or a['bound']==b['bound']:
            raise ValueError('The locked graph pair must differ only by actor binding')
        replay_rows.extend((left,right))
    if (len(raw_rows)!=20 or len(replay_rows)!=38
            or len({r['family'] for r in raw_rows})!=10 or len({r['family'] for r in replay_rows})!=10):
        raise ValueError('The Cornell matched panel counts changed')
    panels = {}
    for key,rows in [('original_frames',raw_rows),('same_viewport_same_location',replay_rows)]:
        for row in rows:
            if image_sha256(Path(row['path']))!=row['sha256']:
                raise ValueError('An evaluated Cornell file changed after activation extraction')
        idx = [bank[r['sha256']] for r in rows]
        fixed = [r | {'size_px':r['pixel_size']} for r in rows]
        panels[key] = (fixed,values[idx])
    return panels


def score(panel: AnchoredPanel, templates: dict) -> dict:
    result = {}
    for mode,template in templates.items():
        rows,pairs = [],[]
        for held in panel.groups:
            donors = tuple(group for group in panel.groups if group!=held)
            a,b = panel.score(held,donors,template)
            rows.extend(a)
            pairs.extend(b)
        ranking = [{'family':r['family'],'total':1,
                    'correct':.5 if abs(r['foil_gain'])<=1e-10 else float(r['foil_gain']>0)} for r in rows]
        result[mode] = summary(rows,pairs) | {'foil_accuracy':ci(ranking,'correct')}
    a,b = (result[mode]['image_scores'] for mode in templates)
    if any(x['sha256']!=y['sha256'] or x['blind_error']!=y['blind_error'] or x['baseline']!=y['baseline']
           for x,y in zip(a,b,strict=True)):
        raise ValueError('The two external actor templates must share every Cornell baseline and test image')
    return result


def run() -> dict:
    DESTINATION.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    lock = read_lock()
    fits,templates,train_families,train_hashes = genoese()
    torch.save({'feature_contract':CONTRACT.fingerprint(),'templates':templates,'fits':fits},DESTINATION/'frozen_genoese.pt')
    atomic_json(DESTINATION/'fits.json',fits)
    results = {}
    for name,(rows,target) in cornell(lock).items():
        if train_families & {r['family'] for r in rows} or train_hashes & {r['sha256'] for r in rows}:
            raise ValueError('The external Cornell panel overlaps a Genoa training image or family')
        results[name] = score(AnchoredPanel(rows,target),templates)
    result = {'lock_sha256':sha256(LOCK.read_bytes()).hexdigest(),'frozen_fits':fits,'panels':results}
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    answer = run()
    print(json.dumps({name:{arm:{k:row[k]['estimate'] for k in ('vs_blind','paired_fve','foil_accuracy')}
                            for arm,row in panel.items()} for name,panel in answer['panels'].items()},indent=2))

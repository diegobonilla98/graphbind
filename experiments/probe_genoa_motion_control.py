"""Compare reciprocal role changes with same-holder motion in original frames."""
from hashlib import sha256
import json
from math import dist
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from experiments.prepare_genoa_handover import DESTINATION as GENOA, frame_at
from experiments.prepare_scoped_role_readout import GRID, SITE
from experiments.probe_genoa_handover import SIDES, extract
from experiments.probe_genoa_location_residual import MUG, PILLOW, load
from experiments.probe_phase_matched_handover import ci
from experiments.probe_phase_matched_residual import blind_weights, fit_amplitude, pair_matrix
from experiments.probe_physical_handover import grams, normalized_gram, squared_distance, symbol_views
from experiments.probe_psg_spatial_factors import errors
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

OUT = GENOA/'matched_motion'
PANELS = {'mug':MUG, 'pillow':PILLOW}
CLIPS = GENOA/'clip_provenance.json'
OFFSETS = (1,2,3,4)


def cell(center, size):
    return [int(12*center[0]/size[0]), int(4*center[1]/size[1])]


def prepare():
    OUT.mkdir(exist_ok=False)
    clips = {(r['family'],r['configuration']): r for r in json.loads(CLIPS.read_text())['records']}
    comparisons = []
    for item, panel in PANELS.items():
        source = json.loads((panel/'protocol.json').read_text())
        rows = {(row['family'],row['position'],row['holder']): row for row in source['rows']}
        for family,phase in source['near_location_keys']:
            pair = [rows[family,phase,side] for side in SIDES]
            if pair[0]['graph_cell']!=pair[1]['graph_cell']:
                raise ValueError('Opposite holders must share the exact graph location')
            key = f'{item}_{family.split("_")[1]}_{phase}'
            comparison = {'id':key, 'anchors':pair, 'candidates':[]}
            canvas = Image.new('RGB',(1280,470),'#ebebe7')
            draw = ImageDraw.Draw(canvas)
            for y, (anchor,other) in enumerate(zip(pair,reversed(pair),strict=True)):
                clip = clips[family,anchor['configuration']]
                if image_sha256(Path(clip['path']))!=clip['sha256'] or image_sha256(Path(anchor['path']))!=anchor['sha256']:
                    raise ValueError('The reviewed clip or anchor changed')
                center = anchor['center_px']
                x0,y0 = center[0]-184,center[1]-132
                crop = (x0,y0,x0+368,y0+292)
                comparison['candidates'].append([])
                for x, offset in enumerate((0,*OFFSETS)):
                    n = anchor['frame']+offset*(-1 if phase=='approach' else 1)
                    if not 0<=n<clip['frames']:
                        continue
                    photo = Image.fromarray(frame_at(clip['path'],n)).crop(crop).resize((256,203))
                    px,py = x*256,y*235+27
                    canvas.paste(photo,(px,py))
                    draw.text((px+4,py-23),f'{anchor["holder"]} {key} f{n} ({offset})',fill='#161616')
                    if offset==0:
                        for q, color in [(center,'#feff00'),(other['center_px'],'#ea00ff')]:
                            u,v = px+round((q[0]-x0)*256/368),py+round((q[1]-y0)*203/292)
                            draw.rectangle((u-4,v-4,u+4,v+4),outline=color,width=2)
                    else:
                        comparison['candidates'][-1].append({'frame':n,'offset':offset,'sheet_xy':[px,py],
                            'crop_xyxy':crop,'clip_path':clip['path'],'clip_sha256':clip['sha256']})
            canvas.save(OUT/f'{key}.jpg',quality=94)
            comparisons.append(comparison)
    inputs = [CLIPS,*(panel/'protocol.json' for panel in PANELS.values())]
    atomic_json(OUT/'precommit.json',{'source_hashes':{str(p):sha256(p.read_bytes()).hexdigest() for p in inputs},
        'comparisons':comparisons,'fixed_visual_cell':SITE,'contract':NativeFeatureContract().fingerprint(),
        'scope':'Same fixed full-camera viewport. Start from all 13 previously adjudicated same-location opposite '
                'holder comparisons. Review up to four adjacent frames per anchor on the side away from transfer. '
                'Choose at most one visibly exclusive same-holder alternate per side with the same graph location. '
                'Match displacement magnitude within the larger of 8 px and 30%, using nearest magnitude then '
                'nearest time. Review all candidates with no activation access. Pool eligible directions by '
                'participant family and retain image centers, vector displacement and temporal offset. '
                'Primary contextual activation and full native target. Fixed native site, coarse RGB and raw '
                'geometry are secondary. Same person controls can come from either anchor; readers can audit '
                'ratios, sample coverage and remaining direction or timing differences. This reuses participant '
                'families and is a follow-up with new control frames.'})


def score(rows, comparisons, targets):
    index = {r['sha256']:i for i,r in enumerate(rows)}
    participant_groups = sorted({r['family'] for r in rows if not r.get('motion')})
    scores = {}
    for name, values in targets.items():
        channels = grams(values)
        results = []
        for held in participant_groups:
            fit = torch.tensor([i for i,r in enumerate(rows) if r['family']!=held and not r.get('motion')])
            left = [int(i) for i in fit if rows[i]['holder']=='left']
            right = [int(i) for i in fit if rows[i]['holder']=='right']
            gram = normalized_gram(channels,fit)
            direction = gram[:,right].mean(1)-gram[:,left].mean(1)
            for c in comparisons:
                anchor,opposite,same = (c[k] for k in ('anchor','opposite','same'))
                if anchor['family']!=held:
                    continue
                i,j,k = (index[row['sha256']] for row in (anchor,opposite,same))
                role = squared_distance(gram,i,j)
                motion = squared_distance(gram,i,k)
                sign = 1 if opposite['holder']=='right' else -1
                projected_role = sign*float(direction[j]-direction[i])
                projected_motion = abs(float(direction[k]-direction[i]))
                results.append({'family':held,'id':c['id'],'anchor_holder':anchor['holder'],'total':1,
                    'role_distance':role,'motion_distance':motion,'role_minus_motion':role-motion,
                    'role_exceeds_motion':1. if role>motion else .5 if role==motion else 0.,
                    'signed_role_projection':projected_role,'absolute_motion_projection':projected_motion,
                    'projected_role_minus_motion':projected_role-projected_motion,
                    'role_rank':1. if projected_role>0 else .5 if projected_role==0 else 0.})
        keys = ('role_exceeds_motion','role_minus_motion','projected_role_minus_motion','role_rank')
        scores[name] = {'summary':{key:ci(results,key) for key in keys},'records':results}
    return scores


def score_reward(rows, comparisons, targets):
    """Keep the same graph for same-holder frames and vary only its holding edge for the foil."""
    anchors = [row for row in rows if not row.get('motion')]
    groups = [r['family'] for r in anchors]
    index = {r['sha256']:i for i,r in enumerate(rows)}
    views = [symbol_views(SceneGraph.model_validate_json(row['graph'])) for row in rows]
    items = [next(key[1] for key in view['inventory'] if key[0]=='category') for view in views[:len(anchors)]]
    pair_groups, contrasts = pair_matrix([r | {'position':f'{item}:{r["position"]}'}
                                         for r,item in zip(anchors,items,strict=True)])
    output = {}
    for name, target in targets.items():
        channels = grams(target)
        image_scores, trial_scores, fits = [], [], []
        for family in sorted({c['anchor']['family'] for c in comparisons}):
            fit = torch.tensor([i for i,row in enumerate(anchors) if row['family']!=family])
            trials = [c for c in comparisons if c['anchor']['family']==family]
            trial_indices = [tuple(index[c[k]['sha256']] for k in ('anchor','opposite','same')) for c in trials]
            query = torch.tensor(sorted({i for triple in trial_indices for i in triple}))
            gram = normalized_gram(channels,fit)
            amplitude, dot, energy = fit_amplitude(channels[:,:len(anchors),:len(anchors)],contrasts,pair_groups,
                                                   family,groups)
            fits.append({'family':family,'amplitude':amplitude,'inner_dot':dot,'inner_energy':energy})
            estimate = contrasts[[k!=family for k in pair_groups]].mean(0)[fit]
            blind = blind_weights(views,fit,query)
            correction = estimate*(amplitude/2)
            mean = torch.full_like(blind,1/len(fit))
            modes = {'train_mean':mean,'actor_blind':blind,'left':blind-correction,'right':blind+correction}
            measured = {key:errors(w,gram,fit,query).tolist() for key,w in modes.items()}
            margin = {}
            for i,j in enumerate(query.tolist()):
                values = {key:values[i] for key,values in measured.items()}
                margin[j] = values['left']-values['right']
                cost = values[rows[j]['holder']]
                image_scores.append({'family':family,'sha256':rows[j]['sha256'],'motion':bool(rows[j].get('motion')),
                    'total':1,'baseline':values['train_mean'],'fve_numerator':values['train_mean']-cost,
                    'vs_blind':values['actor_blind']-cost,'errors':values,
                    'correct':.5 if margin[j]==0 else float((margin[j]>0)==(rows[j]['holder']=='right'))})
            for c,(i,j,k) in zip(trials,trial_indices,strict=True):
                direction = 1 if rows[j]['holder']=='right' else -1
                role = direction*(margin[j]-margin[i])
                motion = abs(margin[k]-margin[i])
                trial_scores.append({'family':family,'id':c['id'],'anchor_holder':rows[i]['holder'],'total':1,
                    'role_shift_toward_true_holder':role,'same_holder_shift':motion,'role_minus_motion':role-motion,
                    'role_exceeds_motion':.5 if role==motion else float(role>motion)})
        output[name] = {'fve':ci(image_scores,'fve_numerator','baseline'),'vs_blind':ci(image_scores,'vs_blind','baseline'),
            'accuracy':ci(image_scores,'correct'),'role_minus_motion':ci(trial_scores,'role_minus_motion'),
            'role_exceeds_motion':ci(trial_scores,'role_exceeds_motion'),
            'image_scores':image_scores,'trial_scores':trial_scores,'fits':fits}
    return output


def run():
    precommit = json.loads((OUT/'precommit.json').read_text())
    decisions = json.loads((OUT/'grip_decisions.json').read_text())
    for path,digest in precommit['source_hashes'].items():
        if sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Changed precommitted source {path}')
    frames = OUT/'frames'
    frames.mkdir(exist_ok=False)
    controls, comparisons = [], []
    if set(decisions)!={p['id'] for p in precommit['comparisons']}:
        raise ValueError('Every predeclared image pair requires a grip decision')
    for p in precommit['comparisons']:
        for i, (anchor, other) in enumerate(zip(p['anchors'],reversed(p['anchors']),strict=True)):
            review = decisions[p['id']][anchor['holder']]
            options = []
            role_distance = dist(anchor['center_px'],other['center_px'])
            for candidate in p['candidates'][i]:
                marked = review.get(str(candidate['offset']))
                if marked is None:
                    continue
                x,y,w,h = candidate['crop_xyxy']
                dx,dy = candidate['sheet_xy']
                if not (dx<=marked[0]<dx+256 and dy<=marked[1]<dy+203):
                    raise ValueError(f'Marked center falls outside its viewport: {p["id"]}')
                center = [x+round((marked[0]-dx)*(w-x)/256), y+round((marked[1]-dy)*(h-y)/203)]
                error = abs(dist(anchor['center_px'],center)-role_distance)
                if cell(center,anchor['size_px'])==anchor['graph_cell'] and error<=max(8,0.30*role_distance):
                    options.append((error,candidate['offset'],candidate,center))
            if not options:
                continue
            error,_,ref,center = min(options)
            source = Path(ref['clip_path'])
            if image_sha256(source)!=ref['clip_sha256']:
                raise ValueError(f'Source changed since review: {source}')
            raw = frame_at(source,ref['frame'])
            path = frames/f'{p["id"]}_{anchor["holder"]}.png'
            Image.fromarray(raw).save(path)
            with Image.open(path) as saved:
                if not np.array_equal(np.asarray(saved),raw):
                    raise ValueError(f'Lossless frame export failed: {path}')
            a,b = (symbol_views(SceneGraph.model_validate_json(row['graph'])) for row in (anchor,other))
            if a['actor_blind']!=b['actor_blind'] or a['bound']==b['bound']:
                raise ValueError('The two actor graphs must share every non-actor fact')
            same = anchor | {'path':str(path),'frame':ref['frame'],'center_px':center,'sha256':image_sha256(path),
                             'motion':True,'offset':ref['offset']}
            controls.append(same)
            comparisons.append({'id':p['id'],'anchor':anchor,'opposite':other,'same':same,
                                 'role_displacement_px':role_distance,'motion_displacement_px':dist(anchor['center_px'],center),
                                 'displacement_error_px':error})
    if not controls:
        raise ValueError('No visually confirmed same-location controls match the locked displacement rule')
    atomic_json(OUT/'scored_manifest.json',{'comparisons':comparisons,'review_sha256':image_sha256(OUT/'grip_decisions.json')})
    changed, _, proofs = extract(controls,OUT/'state.json')
    torch.save({'image_sha256':[r['sha256'] for r in controls],**changed},OUT/'motion_targets.pt')
    rows, targets = combine_targets(controls,changed)
    results = {'eligible_control_directions':len(controls),'eligible_comparisons':len({c['id'] for c in comparisons}),
               'eligible_families':len({r['family'] for r in controls}),'cache_verification':proofs,
               'scores':score(rows,comparisons,targets)}
    atomic_json(OUT/'result.json',results)
    atomic_json(OUT/'state.json',{'stage':'completed'})
    return results


def combine_targets(controls,changed):
    anchors, base_targets = [], {}
    for path in PANELS.values():
        rows, tensors, keys, _ = load(path)
        keep = [j for j,r in enumerate(rows) if (r['family'],r['position']) in keys]
        anchors += [rows[j] for j in keep]
        for name, tensor in tensors.items():
            base_targets.setdefault(name,[]).append(tensor[keep])
    rows = anchors + controls
    if len({r['sha256'] for r in rows})!=len(rows):
        raise ValueError('Duplicate image bytes in the same-holder analysis panel')
    targets = {name:torch.cat([*base_targets[name],changed[name]]) for name in changed}
    targets['native_fixed_cell'] = targets['native_full'][:,0:1,SITE[0]*GRID+SITE[1],:]
    return rows, targets


def replay_graph_reward():
    replay = OUT/'graph_reward_replay.json'
    if replay.exists():
        raise FileExistsError(replay)
    comparisons = json.loads((OUT/'scored_manifest.json').read_text())['comparisons']
    controls = [c['same'] for c in comparisons]
    saved = torch.load(OUT/'motion_targets.pt',map_location='cpu',weights_only=True)
    if saved.pop('image_sha256')!=[r['sha256'] for r in controls]:
        raise ValueError('Same-holder target cache changed row identity')
    rows, targets = combine_targets(controls,saved)
    modes = {k:targets[k] for k in ('native_full','contextual_prefill','native_fixed_cell')}
    result = score_reward(rows,comparisons,modes)
    atomic_json(replay,result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({name:row['summary'] for name,row in result['scores'].items()},indent=2))

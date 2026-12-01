"""Estimate the full-native role correction after subtracting donor motion controls."""
import json
from math import dist

import torch

from experiments.prepare_sequential_held_replication import OUT
from experiments.probe_phase_matched_handover import ci
from experiments.probe_phase_matched_residual import blind_weights
from experiments.probe_physical_handover import grams, normalized_gram, symbol_views
from experiments.probe_sequential_same_take import MIN_DIRECTION_COS, OUT as DONOR
from graphbind.image_data import atomic_json, image_sha256
from graphbind.schema import SceneGraph


MODES = ('raw_role_contrast','motion_subtracted_contrast')


def contrast_bank(donor_pairs, index_by_hash):
    raw, adjusted, families, measurements = [],[],[],[]
    for pair in donor_pairs:
        if pair['geometry']['cosine']<MIN_DIRECTION_COS:
            continue
        a,b,m = (pair[k] for k in ('anchor','opposite','same'))
        i,j,k = (index_by_hash[row['sha256']] for row in (a,b,m))
        sign = 1 if b['holder']=='right' else -1
        role = torch.zeros(len(index_by_hash),dtype=torch.float64)
        role[i],role[j] = -sign,sign
        ratio = dist(a['center_px'],b['center_px'])/dist(a['center_px'],m['center_px'])
        motion = torch.zeros_like(role)
        # Orient the same-holder flank on the same right-minus-left axis as the role pair.
        motion[i],motion[k] = sign*ratio,-sign*ratio
        raw.append(role)
        adjusted.append(role-motion)
        families.append(a['family'])
        measurements.append({'take':pair['id'],'family':a['family'],'motion_scale':ratio,
                             'direction_cosine':pair['geometry']['cosine']})
    return dict(zip(MODES,(torch.stack(raw),torch.stack(adjusted)),strict=True)),families,measurements


def amplitude(coefficients, pair_groups, anchor_groups, rows, views, channels):
    calibration = []
    anchors = [i for i,r in enumerate(rows) if not r['motion'] and r['family'] in anchor_groups]
    for held in sorted(set(anchor_groups)):
        fit = torch.tensor([i for i in anchors if rows[i]['family']!=held])
        query = torch.tensor([i for i in anchors if rows[i]['family']==held])
        target = normalized_gram(channels,fit)
        effect = coefficients[[g!=held for g in pair_groups]].mean(0)/2
        if torch.count_nonzero(effect[[i for i,r in enumerate(rows) if r['family']==held]]):
            raise ValueError('A donor calibration fold received part of its own role vector')
        prediction = torch.zeros((len(query),len(rows)),dtype=torch.float64)
        prediction[:,fit] = blind_weights(views,fit,query)
        sign = torch.tensor([1 if ('holder side','right') in views[i]['bound'] else -1 for i in query])
        direction = target@effect
        dot = float(((direction[query]-prediction@direction)*sign).sum())
        norm = len(query)*float(effect@direction)
        calibration.append({'family':held,'dot':dot,'norm':norm,'images':len(query)})
    dot = sum(fold['dot'] for fold in calibration)
    norm = sum(fold['norm'] for fold in calibration)
    return max(0.,min(1.,dot/max(norm,1e-15))),calibration


def evaluate(sample,pairs,rows,index_by_hash,views,channels,donor_families,correction):
    fit = torch.tensor([i for i,r in enumerate(rows) if not r['motion'] and r['family'] in donor_families])
    query = torch.tensor([index_by_hash[r['sha256']] for r in sample])
    target = normalized_gram(channels,fit)
    prediction = torch.zeros((len(query),len(rows)),dtype=torch.float64)
    prediction[:,fit] = blind_weights(views,fit,query)
    means = torch.zeros_like(prediction)
    means[:,fit] = 1/len(fit)
    same = {}
    for mode,w in [('mean',means),('blind',prediction),('left',prediction-correction),('right',prediction+correction)]:
        residual = w.clone()
        residual[torch.arange(len(query)),query] -= 1
        same[mode] = ((residual@target)*residual).sum(1)
    records,ranks = [],{}
    for j,row in enumerate(sample):
        loss = {key:float(values[j]) for key,values in same.items()}
        gain = loss['left']-loss['right']
        ranks[row['sha256']] = gain
        correct = 1 if ('holder side','right') in views[int(query[j])]['bound'] else -1
        records.append({'family':row['family'],'sha256':row['sha256'],'baseline':loss['mean'], 'total':1,
            'fve_numerator':loss['mean']-loss[row['holder']],'vs_blind':loss['blind']-loss[row['holder']],
            'correct':.5 if gain==0 else float(correct*gain>0.),'errors':loss})
    trials = []
    for pair in pairs:
        a,b,c = (pair[k] for k in ('anchor','opposite','same'))
        sign = 1 if b['holder']=='right' else -1
        role = sign*(ranks[b['sha256']]-ranks[a['sha256']])
        motion = abs(ranks[c['sha256']]-ranks[a['sha256']])
        trials.append({'family':a['family'],'total':1,'role_shift':role,'motion_shift':motion,
            'role_minus_motion':role-motion,'role_exceeds_motion':.5 if role==motion else float(role>motion)})
    return {'fve':ci(records,'fve_numerator','baseline'),'vs_blind':ci(records,'vs_blind','baseline'),
            'accuracy':ci(records,'correct'),'role_exceeds_motion':ci(trials,'role_exceeds_motion'),
            'role_minus_motion':ci(trials,'role_minus_motion'),'images':records,'trials':trials}


def run():
    destination = OUT/'motion_adjustment'
    destination.mkdir(exist_ok=False)
    donor_path,sample_path = (p/'scored_manifest.json' for p in (DONOR,OUT))
    donor = json.loads(donor_path.read_text())
    sample_pairs = json.loads(sample_path.read_text())['comparisons']
    sample = [p[k] for p in sample_pairs for k in ('anchor','opposite','same')]
    donors = donor['frames']
    groups = {r['family'] for r in donors}
    if groups&{r['family'] for r in sample}:
        raise ValueError('Motion-adjusted fit and held participants overlap')
    rows = donors+sample
    index_by_hash = {r['sha256']:i for i,r in enumerate(rows)}
    if len(index_by_hash)!=len(rows):
        raise ValueError('A cached image is duplicated across the fit and held rows')
    donor_tensor,held_tensor = DONOR/'targets.pt',OUT/'held_targets.pt'
    protocol = {'manifests':{str(p):image_sha256(p) for p in (donor_path,sample_path)},
                'scope':'Use the same raw native target and shared actor-blind reconstruction. Compare an actor '
                        'correction estimated on donor transfers with its companion difference after subtraction '
                        'of a signed, scaled same-holder motion from that donor take. Both use the same '
                        'donor comparisons with direction cosine >=0.70. Calibrate only on donor families. '
                        'Held inference has no motion, frames, coordinates or image-specific features in the decoder.'}
    atomic_json(destination/'protocol.json',protocol)
    a,b = (torch.load(p,map_location='cpu',weights_only=True) for p in (donor_tensor,held_tensor))
    if a['image_sha256']!=[r['sha256'] for r in donors] or b['sha256']!=[r['sha256'] for r in sample]:
        raise ValueError('Full activation bank ordering changed')
    targets = torch.cat((a['native_full'],b['native_full']))
    channels = grams(targets)
    views = [symbol_views(SceneGraph.model_validate_json(r['graph'])) for r in rows]
    bank,pair_groups,measurements = contrast_bank(donor['comparisons'],index_by_hash)
    results = {}
    for mode,coefficients in bank.items():
        scale,folds = amplitude(coefficients,pair_groups,groups,rows,views,channels)
        correction = coefficients.mean(0)*scale/2
        results[mode] = {'amplitude':scale,'calibration':folds,**evaluate(sample,sample_pairs,rows,index_by_hash,
                                                                       views,channels,groups,correction)}
    raw,adjusted = (results[k]['images'] for k in MODES)
    if any(x['sha256']!=y['sha256'] or x['errors']['blind']!=y['errors']['blind']
           or x['baseline']!=y['baseline'] for x,y in zip(raw,adjusted,strict=True)):
        raise ValueError('Raw and motion-adjusted branches changed the common held baseline')
    contrast = [{'family':x['family'],'baseline':x['baseline'],'gain':y['vs_blind']-x['vs_blind']}
                for x,y in zip(raw,adjusted,strict=True)]
    atomic_json(destination/'result.json',{'donor_pairs':measurements,'panels':results,
        'matched_gain_adjusted_minus_raw':ci(contrast,'gain','baseline')})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

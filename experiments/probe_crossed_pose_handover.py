"""Score verified reciprocal sole holds against pre-existing disjoint donors."""
import json
from math import dist
from pathlib import Path

from PIL import Image
import numpy as np
import torch

from experiments.prepare_crossed_pose_handover import OUT, CROP_HEIGHT
from experiments.prepare_mocap_handover_panel import track_tables
from experiments.prepare_ball_handover import OUT as BALL_SOURCE
from experiments.prepare_genoa_handover import frame_at
from experiments.probe_ball_handover import DESTINATION as BALL, QUERY, QUESTION
from experiments.probe_genoa_handover import graph_for
from experiments.probe_genoa_motion_control import cell, score_reward
from experiments.probe_physical_handover import grams, normalized_gram
from experiments.probe_psg_spatial_factors import errors
from experiments.probe_sequential_held_replication import extract_held_targets
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def run() -> None:
    review = OUT/'paired_review'
    destination = OUT/'scored_pairs'
    destination.mkdir(exist_ok=False)
    manifest_path,decisions_path = (review/name for name in ('review_manifest.json','grip_decisions.json'))
    manifest = read(manifest_path)
    inspected = read(decisions_path)
    rows = manifest['trials']
    if set(inspected)!={str(r['review_order']) for r in rows}:
        raise ValueError('A visually reviewed pair is missing a decision')
    accepted = [r for r in rows if inspected[str(r['review_order'])]['accept'] and r['split']=='held']
    donor_path,target_path = (BALL/name for name in ('scored_manifest.json','held_targets.pt'))
    donors = read(donor_path)['donors']
    world_pairs,frames = [],[]
    for r in accepted:
        if r['item']!='basketball' or r['family'] in {d['family'] for d in donors}:
            raise ValueError('The retained frozen donors do not support this held pair')
        holders = inspected[str(r['review_order'])]['holders_kinect_1']
        centers = inspected[str(r['review_order'])]['centers_kinect_1_px']
        if sorted(holders)!=['left','right'] or image_sha256(Path(r['sheet']))!=r['sheet_sha256']:
            raise ValueError('A verified reciprocal grip needs both sides and its original review')
        pair = []
        for i,holder in enumerate(holders):
            source = r['clips']['Kinect_1'][i]
            path = Path(source['path'])
            if image_sha256(path)!=source['sha256']:
                raise ValueError(f'Changed source at {path}')
            number = r['frames']['Kinect_1'][i]
            full = frame_at(path,number)
            center = centers[i]
            if not (0<=center[0]<1920 and 0<=center[1]<CROP_HEIGHT):
                raise ValueError(f'Manual center falls outside {r["id"]} frame {number}')
            location = cell(center,(1920,CROP_HEIGHT))
            pixels = full[:CROP_HEIGHT]
            exported = destination/f'{r["id"]}_{holder}.png'
            Image.fromarray(pixels).save(exported)
            with Image.open(exported) as check:
                if pixels.shape!=(CROP_HEIGHT,1920,3) or not np.array_equal(np.asarray(check),pixels):
                    raise ValueError('Changed original pixels when exporting the fixed viewport')
            pair.append({'family':r['family'],'position':r['id'],'holder':holder,'graph_cell':location,
                         'center_px':center,'path':str(exported),'sha256':image_sha256(exported),
                         'frame':number,'world_position_m':r['world_positions_m'][i],
                         'graph':canonical_graph_json(graph_for(holder,location,'basketball')),
                         'source_clip_sha256':source['sha256']})
        if pair[0]['graph_cell']!=pair[1]['graph_cell']:
            raise ValueError('The source image-plane positions fall in different graph cells')
        frames.extend(pair)
        world_pairs.append({'id':r['id'],'frames':pair,'position_delta_m':r['position_delta_m'],
                            'rotation_delta_deg':r['rotation_delta_deg'],
                            'rgb_center_delta_px':dist(*(p['center_px'] for p in pair))})
    previous = read(BALL/'continuous_position_decoder.json')['source_sha256']
    for path in (donor_path,target_path):
        if image_sha256(path)!=previous[path.name]:
            raise ValueError('The established donor bank differs from its historical receipt')
    if not world_pairs:
        raise ValueError('No verified held pair is available to score')
    atomic_json(destination/'protocol.json',{'inputs':{str(p):image_sha256(p)
                for p in (manifest_path,decisions_path,donor_path,target_path)},
                'pairs':world_pairs,'fit_families':sorted({d['family'] for d in donors}),
                'fit_frames':len(donors),'scope':'Same-phase reciprocal holds at a single matched pose. '
                'Fit only on the earlier disjoint basketball donors. Keep both full-image cameras for '
                'visual verification and score the original model-camera viewport alone. Report paired '
                'preference and absolute errors, with no same-holder motion statistic in this readout.'})
    native,answers,replay,query_checks = extract_held_targets(frames,destination,QUESTION,QUERY)
    trained = torch.load(target_path,map_location='cpu',weights_only=True,mmap=True)
    digest_index = {h:i for i,h in enumerate(trained['sha256'])}
    donor_indices = [digest_index[d['sha256']] for d in donors]
    targets = {}
    matches = []
    for key,v in native.items():
        for i,r in enumerate(frames):
            if r['sha256'] in digest_index and key!='item_center_geometry':
                previous_features = trained[key][digest_index[r['sha256']]]
                if not torch.equal(previous_features,v[i]):
                    raise ValueError(f'Cached activation replay failed for {key}')
                matches.append({'target':key,'sha256':r['sha256']})
        targets[key] = torch.cat([trained[key][donor_indices],v])
        if targets[key].ndim==2:
            targets[key] = targets[key][:,None,:]
    # The established scorer accepts a triplet. Reusing the anchor leaves its
    # third entry unused here. Motion values are never returned.
    pairs = [{'id':c['id'],'anchor':c['frames'][0],'opposite':c['frames'][1],
              'same':c['frames'][0]} for c in world_pairs]
    scored = score_reward(donors+frames,pairs,targets)
    result = {name:{k:v[k] for k in ('fve','vs_blind','accuracy','image_scores','fits')}
              | {'pair_preference':[{k:r[k] for k in ('id','role_shift_toward_true_holder')}
                                    for r in v['trial_scores']]}
              for name,v in scored.items()}
    atomic_json(destination/'result.json',{'scores':result,'direct_choices':answers,
                'matched_previous_feature_rows':matches,'native_repeat_checks':replay,
                'query_repeat_checks':query_checks})
    atomic_json(destination/'state.json',{'stage':'complete','held_pairs':len(world_pairs)})


def geometry_weights(x,take,queries,alpha):
    train = x[take]
    center = train.mean(0)
    scale = train.std(0,unbiased=False).clamp_min(1e-8)
    train = (train-center)/scale
    held = (queries-center)/scale
    penalty = alpha*len(take)*torch.eye(train.shape[1],dtype=train.dtype)
    return held @ torch.linalg.solve(train.T @ train + penalty,train.T) + 1/len(take)


def position_control():
    folder = OUT/'scored_pairs'
    protocol = read(folder/'protocol.json')
    rows = [r for p in protocol['pairs'] for r in p['frames']]
    donors = read(BALL/'scored_manifest.json')['donors']
    old = torch.load(BALL/'held_targets.pt',map_location='cpu',weights_only=True,mmap=True)
    new = torch.load(folder/'held_targets.pt',map_location='cpu',weights_only=True,mmap=True)
    pos_source = BALL_SOURCE/'shortlist.json'
    directions = {r['direction']:r for r in read(pos_source)['records']}
    donor_xyz = []
    for r in donors:
        take = directions[r['position']]
        path = Path(take['track'])
        if image_sha256(path)!=take['track_sha256']:
            raise ValueError('The existing geometry donor track changed')
        time,xyz,*_ = track_tables(path.read_bytes())
        fps,_,_,offset,_ = take['synchronization']
        i = np.argmin(abs(time-(r['frame']/fps-offset)))
        if not np.isfinite(xyz[i]).all():
            raise ValueError('Missing tracked donor geometry')
        donor_xyz.append(xyz[i].tolist())
    if new['sha256']!=[r['sha256'] for r in rows]:
        raise ValueError('Held activation order differs from the locked pose pair')
    alpha_grid = (.01,.03,.1,.3,1.,3.,10.)
    geometry = {'image_center':[r['center_px'] for r in donors+rows],
                'world_center':donor_xyz+[r['world_position_m'] for r in rows]}
    atomic_json(folder/'position_control_protocol.json',{'sources':{
        str(p):image_sha256(p) for p in (folder/'protocol.json',folder/'held_targets.pt',
                                       pos_source,BALL/'held_targets.pt')},
        'features':geometry,'alphas':alpha_grid,
        'scope':'Retrospective linear geometry ablation. Each branch chooses ridge on prior donor '
                'families exclusively. Raw coordinates are external to the strict bottleneck.'})
    nd = len(donors)
    fit = torch.arange(nd)
    held = torch.arange(nd,nd+len(rows))
    side = torch.tensor([1. if r['holder']=='right' else -1. for r in donors+rows],dtype=torch.float64)[:,None]
    groups = {r['family'] for r in donors}
    donor_index = [old['sha256'].index(r['sha256']) for r in donors]
    results = {}
    for name in ('native_full','native_fixed_cell','contextual_prefill','role_query'):
        data = torch.cat([old[name][donor_index],new[name]])
        channels = grams(data if data.ndim>2 else data[:,None,:])
        gram = normalized_gram(channels,fit)
        baseline = errors(torch.full((len(held),nd),1/nd,dtype=torch.float64),gram,fit,held)
        tests = {}
        for key,value in geometry.items():
            coords = torch.tensor(value,dtype=torch.float64)
            branches = {}
            for label,design in {'blind':coords,'bound':torch.cat([coords,side],dim=1)}.items():
                candidates = []
                for alpha in alpha_grid:
                    total = 0.
                    for family in groups:
                        train = torch.tensor([i for i,r in enumerate(donors) if r['family']!=family])
                        valid = torch.tensor([i for i,r in enumerate(donors) if r['family']==family])
                        w = geometry_weights(design,train,design[valid],alpha)
                        total += float(errors(w,normalized_gram(channels,train),train,valid).sum())
                    candidates.append((total,alpha))
                _,alpha = min(candidates)
                queries = design[held]
                w = geometry_weights(design,fit,queries,alpha)
                mse = errors(w,gram,fit,held)
                branches[label] = {'alpha':alpha,'mse':mse.tolist(),
                                   'fve':1-float(mse.sum()/baseline.sum())}
                if label=='bound':
                    reversed_query = torch.cat([coords[held],-side[held]],dim=1)
                    w = geometry_weights(design,fit,reversed_query,alpha)
                    reversed_mse = errors(w,gram,fit,held)
                    branches[label] |= {'reversed_mse':reversed_mse.tolist(),
                                        'ranks':int((mse<reversed_mse).sum())}
            branches['fve_gain'] = branches['bound']['fve']-branches['blind']['fve']
            tests[key] = branches
        results[name] = tests
    atomic_json(folder/'position_control.json',{'results':results})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

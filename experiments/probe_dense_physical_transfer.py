"""Test alternate frozen patch fields on the locked physical holder changes."""
import json
from pathlib import Path

import torch

from experiments.calibrate_relational_target import OUTPUT
from experiments.prepare_ball_handover import OUT as BALL
from experiments.prepare_sequential_held_replication import OUT as HELD
from experiments.probe_role_query_transfer import panels, score_external, score_within_lab
from experiments.probe_vision_encoder_transfer import FIXED_PATCH, MODELS, PATCH_GRID, collect
from graphbind.image_data import atomic_json, image_sha256


OUT = OUTPUT/'dense_physical_transfer'


def scopes():
    fit,views,sources = panels()
    held_path = HELD/'scored_manifest.json'
    ball_path = BALL/'scored/scored_manifest.json'
    ball_verified = BALL/'scored/verified_result.json'
    sources += [held_path,ball_path,ball_verified]
    held = json.loads(held_path.read_text())['comparisons']
    ball = json.loads(ball_path.read_text())
    if json.loads(ball_verified.read_text())['manifest_sha256']!=image_sha256(ball_path):
        raise ValueError('The second-camera verified basketball manifest changed')
    ball_id = json.loads(ball_verified.read_text())['held_id']
    only_ball, = [r for r in ball['comparisons'] if r['id']==ball_id and r['geometry']['strict']]
    neat, = views['cornell_strict']
    untouched_cornell = [r for r in fit['cornell'] if r['family']!=neat['anchor']['family']]
    return {
        'genoa_within_lab':(fit['genoa'],views['genoa'],True),
        'genoa_from_cornell':(fit['cornell'],views['genoa'],False),
        'cornell_held_box':(fit['cornell'],held,False),
        'cornell_held_box_from_genoa':(fit['genoa'],held,False),
        'cornell_strict_box':(untouched_cornell,[neat],False),
        'cornell_strict_basketball':(ball['donors'],[only_ball],False),
    },sources


def run():
    OUT.mkdir(exist_ok=False)
    tests,sources = scopes()
    registry = {}
    for donors,held,_ in tests.values():
        images = donors+[r[k] for r in held for k in ('anchor','opposite','same')]
        for row in images:
            registry.setdefault(row['sha256'],Path(row['path']))
    atomic_json(OUT/'protocol.json',{'models':MODELS,'sources_sha256':{str(p):image_sha256(p) for p in sources},
        'fixed_patch':FIXED_PATCH,'frames':list(registry),
        'scope':'One fixed square viewport for each original camera frame. Use the same family separation, '
                'location symbols, signed motion contrast, and readout model as in the frozen Qwen tests. '
                'Primary outcome is the entire native final-layer patch field. A fixed native patch and mean '
                'patch are secondary targets. No boxes, geometry or pixels enter the readout.'})
    results = {}
    for key,spec in MODELS.items():
        destination = OUT/key
        destination.mkdir()
        cache = collect(spec,registry,destination)
        torch.cuda.empty_cache()
        row,col = FIXED_PATCH
        banks = {'all_patches':{k:v.flatten() for k,v in cache.items()},
                 'fixed_patch':{k:v[row*PATCH_GRID+col] for k,v in cache.items()},
                 'mean_patch':{k:v.float().mean(0) for k,v in cache.items()}}
        scores = {}
        for name,(train,held,within) in tests.items():
            score = score_within_lab if within else score_external
            scores[name] = {k:score(train,held,bank) for k,bank in banks.items()}
            atomic_json(destination/f'{name}.json',scores[name])
        results[key] = scores
        atomic_json(destination/'state.json',{'stage':'completed'})
    atomic_json(OUT/'result.json',{'scores':results,'frame_count':len(registry)})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

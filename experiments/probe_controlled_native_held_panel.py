"""Evaluate the matched free native checkpoints on a larger held composition panel."""
from collections import defaultdict
from hashlib import sha256
import json
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.probe_controlled_batched_exploration import SAMPLES, sampled_batch
from experiments.probe_controlled_native_exploration import CACHE
from experiments.probe_controlled_native_joint import ARM, FrozenGraphBasis
from experiments.probe_controlled_native_neutral_start import OUT as NEUTRAL
from experiments.probe_controlled_native_warmstart_window import restore_parser, state_for_parser
from experiments.train_controlled_readiness_parser import roles
from experiments.train_relational_residual import SETTINGS, load_examples, load_model
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_autoencoder import load_reset_checkpoint
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.schema import SceneGraph

PREVIOUS = OUTPUT/'controlled_native_centered_joint'
OUT = OUTPUT/'controlled_native_held_panel'
FAMILIES = 12
ARMS = ('joint','decoder_only')


def locked_panel(splits: dict, old: dict, *, other_held_ids=(), seed=SEED):
    by_family = defaultdict(list)
    excluded = {r['family'] for r in old['before']}
    ids = set(other_held_ids)
    excluded.update(r['source_group'] for r in splits['unseen_codes'] if r['id'] in ids)
    for row in splits['unseen_codes']:
        if row['source_group'] not in excluded:
            by_family[row['source_group']].append(row)
    order = sorted(by_family,key=lambda key:sha256(f'{seed}:native-held-expansion:{key}'.encode()).digest())[:FAMILIES]
    selected = [row for key in order for row in sorted(by_family[key],key=lambda row:row['variant'])]
    train_families = {r['source_group'] for r in splits['train']}
    train_hashes = {r['provenance']['image_sha256'] for r in splits['train']}
    if (len(selected)!=2*FAMILIES or any(r['source_group'] in train_families for r in selected)
            or any(r['provenance']['image_sha256'] in train_hashes for r in selected)
            or len({r['provenance']['image_sha256'] for r in selected})!=len(selected)
            or any({r['variant'] for r in by_family[key]}!={0,1} for key in order)):
        raise ValueError('Expanded held panel changed the disjoint native composition contract')
    return selected


def evaluate_image(model, basis, head, row, record, seed, reference_mse, crossed_head=None):
    expected = SceneGraph.model_validate(row['graph'])
    expected_code = canonical_graph_json(expected)
    expected_roles = roles(expected,'holding')
    batch,took = sampled_batch(model,record,seed,SAMPLES,verify_scores=False)
    h = record.levels.to(model.controller.device).float()
    native = [graph for graph,_,_ in batch if graph is not None]
    losses = iter(basis.losses(native,head,h).tolist()) if native else iter(())
    crossed = (iter(basis.losses(native,crossed_head,h).tolist())
               if native and crossed_head is not None else iter(()))
    draws = []
    for graph,_,entry in batch:
        draws.append(entry | {'all_attempt_loss':reference_mse if graph is None else next(losses),
                              'complete':int(graph is not None),'exact':int(entry.get('graph')==expected_code),
                              'holding_exact':int(graph is not None and roles(graph,'holding')==expected_roles)})
        if crossed_head is not None:
            draws[-1]['crossed_loss'] = reference_mse if graph is None else next(crossed)
    return {'draws':draws,'seconds':took}


def summarize(rows):
    records = []
    for r in rows:
        for i,(a,b) in enumerate(zip(r['arms']['joint']['draws'],r['arms']['decoder_only']['draws'],strict=True)):
            row = {'family':r['family'],'image':r['id'],'draw':i,'total':1,'baseline':r['mean_loss'],
                   'joint_loss':a['all_attempt_loss'],'decoder_only_loss':b['all_attempt_loss']}
            row['fve_gain'] = row['decoder_only_loss']-row['joint_loss']
            if 'crossed_loss' in a:
                row['joint_actor_gain_under_frozen_actor_decoder'] = row['decoder_only_loss']-a['crossed_loss']
                row['joint_decoder_gain_on_joint_actor_graphs'] = a['crossed_loss']-row['joint_loss']
                row['joint_decoder_gain_on_frozen_actor_graphs'] = row['decoder_only_loss']-b['crossed_loss']
            for key in ('complete','exact','holding_exact'):
                row[f'{key}_gain'] = a[key]-b[key]
                row[f'{key}_joint'] = a[key]
                row[f'{key}_decoder_only'] = b[key]
            row['same_graph'] = a.get('graph')==b.get('graph') and bool(a.get('graph'))
            records.append(row)
    den = sum(r['baseline'] for r in records)
    scores = {arm:{'fve':1-sum(r[f'{arm}_loss'] for r in records)/den,
                   **{k:sum(r[f'{k}_{arm}'] for r in records) for k in ('complete','exact','holding_exact')}} for arm in ARMS}
    contrasts = {key:family_interval(records,key,'baseline' if key=='fve_gain' else 'total',SEED,10000)
                 for key in ('fve_gain','complete_gain','exact_gain','holding_exact_gain')}
    if 'joint_actor_gain_under_frozen_actor_decoder' in records[0]:
        contrasts.update({key:family_interval(records,key,'baseline',SEED,10000) for key in (
            'joint_actor_gain_under_frozen_actor_decoder','joint_decoder_gain_on_joint_actor_graphs',
            'joint_decoder_gain_on_frozen_actor_graphs')})
    return {'draws_per_arm':len(records),'scores':scores,'contrasts':contrasts,
            'identical_complete_graph_pairs':sum(r['same_graph'] for r in records),'records':records}


@torch.no_grad()
def run(destination=OUT, previous=PREVIOUS, *, other_held_ids=(), seed=SEED, crossed=False):
    destination.mkdir(exist_ok=False)
    started = time.monotonic()
    manifest = CACHE/'manifest.json'
    splits = json.loads(manifest.read_text())['splits']
    prior_outcome = json.loads((previous/'result.json').read_text())
    prior_protocol = json.loads((previous/'protocol.json').read_text())
    if sha256(manifest.read_bytes()).hexdigest()!=prior_protocol['render_manifest_sha256']:
        raise ValueError('The archived native checkpoints were trained on a different manifest')
    rows = locked_panel(splits,prior_outcome,other_held_ids=other_held_ids,seed=seed)
    files = [NEUTRAL/'candidate.pt',previous/'native_joint.pt',previous/'decoder_heads.pt']
    protocol = {'checkpoints':{str(p):sha256(p.read_bytes()).hexdigest() for p in files},
                'held_ids':[r['id'] for r in rows],'families':FAMILIES,'common_seed':seed+82460,
                'draws_per_image':SAMPLES,
                'matched_optimizer_steps':prior_outcome['matched_steps'],
                'same_sample_crossed_decoders':crossed,
                'scope':'Follow-up evaluation of two frozen checkpoints after matched native optimizer steps. '
                        'No fit or selection for these checkpoints uses these held families. Both arms use the same batched '
                        'free indexed sampling and the same random seed per image. All attempts count. '
                        'A failed attempt uses the identical TRAIN-mean MSE for that image.'}
    atomic_json(destination/'protocol.json',protocol)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(json.loads(SETTINGS.read_text()),SOURCE/'supervised_initialization.pt')
    model.use_indexed_parser()
    load_reset_checkpoint(files[0],model,restore_rng=False)
    model.eval()
    model.readouts['spatial_graph'].queries.copy_(model.readouts['spatial_bag'].queries)
    basis = FrozenGraphBasis(model,load_examples(splits['train']))
    actors = {'decoder_only':state_for_parser(model)}
    stats = (model.spatial_mean.clone(),model.spatial_variance.clone())
    load_reset_checkpoint(files[1],model,restore_rng=False)
    actors['joint'] = state_for_parser(model)
    if not all(torch.equal(a,b) for a,b in zip(stats,(model.spatial_mean,model.spatial_variance),strict=True)):
        raise ValueError('The TRAIN normalization was not reproduced from the original fit')
    checkpoint = torch.load(files[2],map_location='cpu',weights_only=True,mmap=True)['heads']
    heads = {key:checkpoint[key].to(model.controller.device) for key in ARMS}
    outcomes = []
    for i,row in enumerate(rows):
        record = feature_for(row,CACHE,model.contract)
        native = record.levels.to(model.controller.device).float()
        mean_loss = float(model.normalized_mse(model.spatial_mean,native,ARM))
        result = {'family':row['source_group'],'id':row['id'],'mean_loss':mean_loss,'arms':{}}
        for arm in ARMS:
            restore_parser(model,actors[arm])
            opposite = 'joint' if arm=='decoder_only' else 'decoder_only'
            result['arms'][arm] = evaluate_image(model,basis,heads[arm],row,record,protocol['common_seed']+i,
                                                mean_loss,crossed_head=heads[opposite] if crossed else None)
        outcomes.append(result)
        atomic_json(destination/'attempts.json',outcomes)
    result = summarize(outcomes) | {'seconds':time.monotonic()-started,'decoder_heads_exactly_equal':torch.equal(
        heads['joint'],heads['decoder_only'])}
    atomic_json(destination/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps(run()['contrasts'],indent=2))

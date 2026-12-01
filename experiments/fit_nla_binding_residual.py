"""Fit a patch-shared edge correction using graph-only reconstruction on saved TRAIN pairs."""
import argparse
from pathlib import Path
import shutil
import time

import torch

from experiments.probe_nla_instance_swaps import summarize
from experiments.probe_nla_spatial import read
from experiments.probe_nla_spatial_bands import BANDS, spatial_bands
from graphbind.image_data import atomic_json, image_sha256

RANKS = (32, 128)
RIDGES = (.01, .1, 1.)
ARMS = ('fine_mixer', 'all_band_mixer')


def field_parts(fields):
    return {name:torch.stack([spatial_bands(field)[name].reshape_as(field) for field in fields])
            for name in BANDS}


def fit_basis(update, residual):
    """Estimate sufficient statistics with spatially shared channel weights."""
    x = update.flatten(0, 1)
    y = residual.flatten(0, 1)
    gram = x.T@x
    cross = x.T@y
    values, vectors = torch.linalg.eigh(gram)
    scale = values[-1].clamp_min(1e-10)
    count = max(RANKS)
    basis = vectors[:, -count:].flip(1).contiguous()
    return basis, values[-count:].flip(0).clamp_min(0)/scale, basis.T@cross/scale


def mixer(state, spec):
    rank, damping = spec
    basis, eigen, response = state
    return basis[:, :rank], response[:rank] / (eigen[:rank,None] + damping)


def update_for(parts, mixers, fine):
    correction = fine*parts['within_region']
    for band, (basis, readout) in mixers.items():
        correction = correction + (parts[band]@basis)@readout
    return correction


def training_statistics(parts, residual, fine, idx):
    return {band:fit_basis(parts[band][idx], target[idx]) for band,target in
            field_parts(residual-fine*parts['within_region']).items()}


def model_from(stats, arm, spec):
    names = ('within_region',) if arm == 'fine_mixer' else BANDS
    return {name:mixer(stats[name],spec) for name in names}


def choose(train, fine):
    bag = train['pred']['bag']
    parts = field_parts(train['pred']['graph']-bag)
    residual = train['targets']-bag
    fold_id = torch.tensor([int(r['image_sha256'][:8],16)%4 for r in train['records']])
    trials = {arm:{(rank, penalty):[] for rank in RANKS for penalty in RIDGES} for arm in ARMS}
    initial, bag_losses, total = [], [], []
    for fold in range(4):
        train_fold, test_fold = fold_id!=fold, fold_id==fold
        stats = training_statistics(parts,residual,fine,train_fold)
        held = {key:x[test_fold] for key,x in parts.items()}
        y = residual[test_fold]
        initial.append(float((y-update_for(held,{},fine)).square().sum(dtype=torch.float64)))
        bag_losses.append(float(y.square().sum(dtype=torch.float64)))
        total.append(float((train['targets'][test_fold]-train['mean']).square().sum(dtype=torch.float64)))
        for arm in ARMS:
            for spec, losses in trials[arm].items():
                prediction = update_for(held,model_from(stats,arm,spec),fine)
                losses.append(float((y-prediction).square().sum(dtype=torch.float64)))
        print('TRAIN family fold',fold,'count',int(test_fold.sum()),flush=True)
    meters, specs = {}, {}
    for arm, options in trials.items():
        specs[arm] = min(options,key=lambda spec:sum(options[spec]))
        meters[arm] = [{'rank':rank,'ridge':penalty,
            'gain_over_fine_points':100*(sum(initial)-sum(losses))/sum(total),
            'gain_over_inventory_points':100*(sum(bag_losses)-sum(losses))/sum(total)}
            for (rank,penalty),losses in options.items()]
    stats = training_statistics(parts, residual, fine, torch.ones_like(fold_id,dtype=torch.bool))
    return {arm:model_from(stats,arm,spec) for arm,spec in specs.items()}, {
        'fold_sizes':torch.bincount(fold_id).tolist(),
        'fine_gain_over_inventory_points':100*(sum(bag_losses)-sum(initial))/sum(total),
        'search':meters, 'specs':specs}


def weighted_loss(error, weight):
    return (error.double().square()*weight).sum((1,2)).tolist()


def evaluate(block, model, fine, weight, *, precomputed=False):
    reconstruction = block['pred']
    if not precomputed:
        bag = reconstruction['bag']
        delta = {k:field_parts(x-bag) for k,x in reconstruction.items() if k!='bag'}
        reconstruction = {'bag':bag} | {k:bag+update_for(parts,model,fine) for k,parts in delta.items()}
    y = block['targets']
    losses = {k:weighted_loss(y-v,weight) for k,v in reconstruction.items()}
    base = weighted_loss(y-block['mean'],weight)
    rows = [{'id':r['id'], 'family':r['family'], 'valid':True,
             'changed':block['wires'][i]['graph']!=block['wires'][i]['foil'],
             'base':base[i], 'edge_bands':{}} | {k:v[i] for k,v in losses.items()}
            for i,r in enumerate(block['records'])]
    if 'without_test_edges' in losses:
        scored, summary = summarize(rows,{})
    else:
        from experiments.probe_nla_spatial_bands import held_result
        scored, summary = held_result(rows,{})
    return scored, summary


def score_pass(summary):
    return (
        summary['graph_minus_bag']['ci95'][0]>0 and summary['graph_minus_foil']['ci95'][0]>0
        and summary['correct_beats_both']>summary['rows']/2
        and ('graph_minus_without_test_edges' not in summary or
             summary['graph_minus_without_test_edges']['ci95'][0]>0)
    )


@torch.inference_mode()
def run(cache, out):
    start = time.monotonic()
    torch.set_num_threads(8)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    cache_protocol = read(cache/'cache_protocol.json')
    fine = cache_protocol['fine_reference']['within_region']
    files = read(cache/'cache_complete.json')['sha256']
    for key,digest in files.items():
        if image_sha256(cache/f'{key}.pt')!=digest:
            raise ValueError(f'Frozen readout cache changed for {key}')
    atomic_json(out/'protocol.json', {'readout_sha256':files,'fine_scale':fine,'ranks':RANKS,'ridge':RIDGES,
        'fit':'Per-band spatially shared low-rank ridge on residual from frozen fine-detail prediction. '
              'Four image-family folds select rank and ridge by full-field MSE using only saved free TRAIN graphs.',
        'selection':'Report both predeclared mixers, choose primary by train CV. Held panels are established '
                    'development diagnostics for the new readout and do not affect training or model selection.',
        'success':'For the chosen mixer, lower 95% family CI above zero vs bag and wrong binding, majority beating '
                  'both, and lower CI above zero vs no tested edges when available. Raw full-field loss is primary.',
        'secondary_metric':'Bounded inverse TRAIN channel variance. Same full field, no target projection. '
                           'For mechanism diagnosis only.'})
    train = torch.load(cache/'train.pt',weights_only=True,mmap=True,map_location='cpu')
    train_resid = train['targets']-train['mean']
    variances = train_resid.square().mean((0,1),dtype=torch.float64)
    weight = (variances + variances.median()).reciprocal()
    weight /= weight.mean()
    models, selection = choose(train,fine)
    chosen = max(ARMS,key=lambda arm:max(t['gain_over_fine_points'] for t in selection['search'][arm]))
    atomic_json(out/'fit.json',selection | {'primary':chosen,
        'weighted_metric_channel_weight_range':[float(weight.min()),float(weight.max())]})
    torch.save({'fine_scale':fine,'models':models,'selected':chosen,'channel_weight':weight},out/'fit.pt')
    saved = torch.load(out/'fit.pt',weights_only=True,mmap=True,map_location='cpu')
    results = {}
    models = {'frozen_fine':{}} | saved['models']
    for name in ('reviewed_instances','emitted_graph_transfer','reviewed_instances_fixed'):
        block = torch.load(cache/f'{name}.pt',weights_only=True,mmap=True,map_location='cpu')
        results[name] = {}
        for metric, w in (('raw',1.),('channel_balanced',saved['channel_weight'])):
            results[name][metric] = {}
            for arm, model in models.items():
                rows, summary = evaluate(block,model,saved['fine_scale'],w)
                results[name][metric][arm] = summary | {'pass':bool(score_pass(summary))}
                atomic_json(out/f'{name}_{metric}_{arm}.json',rows)
            a = results[name][metric][chosen]
            print(name,metric,chosen,'correct vs both',a['correct_beats_both'],'/',a['rows'],
                  'FVE points vs bag/wrong',100*a['graph_minus_bag']['estimate'],
                  100*a['graph_minus_foil']['estimate'],flush=True)
    atomic_json(out/'summary.json',{'primary':chosen,'results':results,'time_seconds':time.monotonic()-start})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))

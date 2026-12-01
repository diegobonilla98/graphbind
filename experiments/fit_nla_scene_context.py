"""Evaluate graph-only readout into a shared frozen Qwen scene-context target."""
import argparse
from pathlib import Path
import shutil
import time

import torch

from experiments.fit_nla_binding_residual import evaluate, score_pass
from experiments.probe_nla_spatial import read
from graphbind.image_data import atomic_json, image_sha256

RIDGES = (.1, 1., 10.)
TARGETS = {'relationships':'relationships','inventory':'inventory','native_pooled':'relationships','query_difference':'query_difference'}


def fit(x,y,valid,prior,penalty):
    """Fit one graph-only prediction function by activation MSE on paired TRAIN data."""
    fallback = y.mean(0)
    mean_y = y[valid].mean(0)
    x, y = x[valid].double(), y[valid].double()-mean_y.double()
    mean_x = x.mean(0)
    x = x-mean_x
    scale = ((x*y).sum()/x.square().sum().clamp_min(1e-12)).clamp_min(0)
    if not prior:
        scale = torch.zeros_like(scale)
    if penalty is None:
        w = torch.zeros((x.shape[1],y.shape[1]), dtype=torch.float64)
    else:
        k = x @ x.T
        k.diagonal().add_(penalty*k.diag().mean().clamp_min(1e-9))
        w = x.T @ torch.linalg.solve(k, y-x*scale)
    return {'mean_y':mean_y, 'mean_x':mean_x.float(), 'fallback':fallback,
            'scale':scale.float(), 'weight':w.float()}


def predict(head,x,valid=None):
    z = x-head['mean_x']
    d = head['scale']*z+z@head['weight']
    decoded = head['mean_y']+d
    return decoded if valid is None else torch.where(valid[:,None],decoded,head['fallback'])


def choose(x,y,valid,folds):
    variants = [(True,None)] + [(prior,p) for prior in (True,False) for p in RIDGES]
    costs = {v:[] for v in variants}
    for fold in range(4):
        fit_rows,dev = folds!=fold, folds==fold
        for v in variants:
            h = fit(x[fit_rows],y[fit_rows],valid[fit_rows],*v)
            r = y[dev]-predict(h,x[dev],valid[dev])
            costs[v].append(float(r.square().sum(dtype=torch.float64)))
    picked = min(costs,key=lambda k:sum(costs[k]))
    return fit(x,y,valid,*picked), fit(x,y,valid,True,None), {
        'selected':dict(zip(('same_basis_prior','ridge'),picked)),
        'fit_trials':[{'same_basis_prior':a,'ridge':p,'cv_squared_error':sum(v)}
                      for (a,p),v in costs.items()]}


def add_query_difference(block):
    block['targets']['query_difference'] = block['targets']['relationships']-block['targets']['inventory']
    for encoding in ('json','verbal'):
        rel = block['states'][f'relationships_{encoding}']
        inv = block['states'][f'inventory_{encoding}']
        block['states'][f'query_difference_{encoding}'] = {key:z-inv[key] for key,z in rel.items()}


def panel_result(block, target, key, head):
    pred = {a:predict(head,x)[:,None,:] for a,x in block['states'][key].items()}
    y = block['targets'][target][:,None,:]
    mean = head['fallback'][None,:]
    test = {'pred':pred,'mean':mean,'targets':y,'records':block['records'],'wires':block['wires']}
    rows,result = evaluate(test,{},0.,1.,precomputed=True)
    shuffled = (y-pred['graph'].roll(1,dims=0)).square().sum(dtype=torch.float64)
    denominator = (y-mean).square().sum(dtype=torch.float64)
    result['wrong_image_message_fve'] = float(1-shuffled/denominator)
    return rows, result | {'pass':bool(score_pass(result))}


@torch.inference_mode()
def run(cache,out,confirmation=None):
    started = time.monotonic()
    torch.set_num_threads(8)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    receipts = read(cache/'complete.json')['sha256']
    for name,digest in receipts.items():
        if image_sha256(cache/f'{name}.pt') != digest:
            raise ValueError('Frozen representation cache has changed')
    data = {k:torch.load(cache/f'{k}.pt',weights_only=True,mmap=True,map_location='cpu') for k in receipts}
    if confirmation is not None:
        source = confirmation/'degree_preserving.pt'
        proof = read(confirmation/'complete.json')['sha256']['degree_preserving']
        if image_sha256(source)!=proof:
            raise ValueError('Confirmatory state cache has changed')
        data['degree_preserving'] = torch.load(source,weights_only=True,mmap=True,map_location='cpu')
        receipts['degree_preserving'] = proof
    for block in data.values():
        add_query_difference(block)
    train = data.pop('train')
    atomic_json(out/'protocol.json', {'state_cache_sha256':receipts,'target_query':TARGETS,
        'selection':'TRAIN-only four family folds select affine centered-scale or ridge readout and mode. '
                    'Fit on original free TRAIN graphs only, with fallback TRAIN mean for invalid graphs. '
                    'Run the same fitted reconstruction on all correct and altered graph messages. '
                    'The relationship prompt and canonical JSON are the primary comparison. Compare an '
                    'inventory prompt, native pooled target and the difference between the two prompted states, '
                    'plus a graph serialization sensitivity.',
        'success':'Paired lower 95% bounds above zero vs bag and wrong, majority beats both, and above zero '
                  'vs deletion of only the tested edges when present. A pass on this target would not establish '
                  'improvement on the original spatial tensor.'})
    folds = torch.tensor([int(r['image_sha256'][:8],16)%4 for r in train['records']])
    valid = torch.tensor([c['graph'] is not None for c in train['wires']])
    results, models, training = {}, {}, {}
    for target,query in TARGETS.items():
        y = train['targets'][target]
        for encoding in ('json','verbal'):
            key = f'{query}_{encoding}'
            arm = f'{target}_{encoding}'
            models[arm], pretrained, training[arm] = choose(train['states'][key]['graph'],y,valid,folds)
            results[arm] = {}
            for name,block in data.items():
                rows,summary = panel_result(block,target,key,models[arm])
                _,diagonal = panel_result(block,target,key,pretrained)
                results[arm][name] = summary | {'scalar_pretrained_prior':diagonal}
                atomic_json(out/f'{arm}_{name}_losses.json',rows)
                print(arm,name,summary['correct_beats_both'],'/',summary['rows'],
                      'FVE points vs bag/wrong',100*summary['graph_minus_bag']['estimate'],
                      100*summary['graph_minus_foil']['estimate'],'pass',summary['pass'],flush=True)
    torch.save(models,out/'fit.pt')
    atomic_json(out/'fit.json',training)
    atomic_json(out/'summary.json',{'results':results,'time_seconds':time.monotonic()-started})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for n in ('cache','out'):
        p.add_argument(n,type=Path)
    p.add_argument('--confirmation',type=Path)
    run(**vars(p.parse_args()))

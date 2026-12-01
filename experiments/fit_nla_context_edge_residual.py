"""Test edge information over a graph-only inventory decoder trained on edge-free inputs."""
import argparse
from pathlib import Path
import shutil
import time

import torch

from experiments.fit_nla_binding_residual import evaluate, score_pass
from experiments.fit_nla_scene_context import TARGETS, add_query_difference, choose, fit, predict
from experiments.probe_nla_spatial import read
from graphbind.image_data import atomic_json, image_sha256


EDGE_SPECS = ('off','scalar',.1,1.,10.)


def fit_edge(x,y,spec):
    x,y = x.double(),y.double()
    if spec=='off':
        return {'scale':0.}
    if spec=='scalar':
        return {'scale':float(((x*y).sum()/x.square().sum().clamp_min(1e-12)).clamp_min(0))}
    gram = x @ x.T
    gram.diagonal().add_(spec*gram.diag().mean().clamp_min(1e-12))
    return {'support':x.float(),'dual':torch.linalg.solve(gram,y).float()}


def edge_update(x,head):
    if 'scale' in head:
        return head['scale']*x
    return (x@head['support'].T)@head['dual']


def tune(bag, edges,y,valid,folds):
    inventory,_,receipt = choose(bag,y,valid,folds)
    setting = receipt['selected']
    costs = {spec:[] for spec in EDGE_SPECS}
    for i in range(4):
        fit_idx, test = folds!=i,folds==i
        base = fit(bag[fit_idx],y[fit_idx],valid[fit_idx],setting['same_basis_prior'],setting['ridge'])
        train = fit_idx & valid
        remainder = y[train]-predict(base,bag[train])
        dev = y[test]-predict(base,bag[test],valid[test])
        for spec in EDGE_SPECS:
            er = fit_edge(edges[train],remainder,spec)
            costs[spec].append(float((dev-edge_update(edges[test],er)).square().sum(dtype=torch.float64)))
    total = {s:sum(c) for s,c in costs.items()}
    choice = min(total,key=total.get)
    best_edge = min(EDGE_SPECS[1:],key=total.get)
    rem = y[valid]-predict(inventory,bag[valid])
    models = {name:fit_edge(edges[valid],rem,spec) for name,spec in
              {'TRAIN_selected':choice,'best_nonzero_candidate':best_edge}.items()}
    return inventory,models,receipt | {'edge_selected':choice,'best_nonzero_candidate':best_edge,
                                         'edge_cv_mse':total}


def panel_result(block,target,key,base,edge):
    states = block['states'][key]
    inv = predict(base,states['bag'])[:,None,:]
    pred = {arm:inv+edge_update(x-states['bag'],edge)[:,None,:] for arm,x in states.items()}
    if not torch.equal(pred['bag'],inv):
        raise ValueError('Node-only prediction must remain exact for empty edges')
    test = {'pred':pred,'mean':base['fallback'][None,:],'targets':block['targets'][target][:,None,:],
            'records':block['records'],'wires':block['wires']}
    rows,res = evaluate(test,{},0.,1.,precomputed=True)
    return rows,res | {'pass': bool(score_pass(res))}


@torch.inference_mode()
def run(cache,confirmation,out):
    started = time.monotonic()
    torch.set_num_threads(8)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    receipts = read(cache/'complete.json')['sha256']
    paths = {name:cache/f'{name}.pt' for name in receipts}
    paths['degree_preserving'] = confirmation/'degree_preserving.pt'
    receipts.update(read(confirmation/'complete.json')['sha256'])
    for key in paths:
        if image_sha256(paths[key]) != receipts[key]:
            raise ValueError(f'Frozen representation differs for {key}')
    atomic_json(out/'protocol.json',{'state_cache_sha256':receipts,'candidates':EDGE_SPECS,
        'scope':'Fair inventory calibration after observing poor zero-edge calibration of full-only readout. '
                'Train a single inventory map from edge-free warm TRAIN messages to image activations. '
                'Train a separate correction from the full-minus-inventory Qwen text state to the remainder. '
                'The same frozen inventory serves every test graph variant. Missing edges give exactly zero '
                'correction. Choose all settings on four warm image-family folds using raw MSE. Both direct '
                'relationship and relationship-minus-inventory contextual targets are registered diagnostics.'})
    blocks = {k:torch.load(path,weights_only=True,mmap=True,map_location='cpu') for k,path in paths.items()}
    for b in blocks.values():
        add_query_difference(b)
    train = blocks.pop('train')
    folds = torch.tensor([int(r['image_sha256'][:8],16)%4 for r in train['records']])
    valid = torch.tensor([c['graph'] is not None for c in train['wires']])
    results,models,training = {},{},{}
    for target,query in TARGETS.items():
        for encoding in ('json','verbal'):
            key = f'{query}_{encoding}'
            arm = f'{target}_{encoding}'
            x = train['states'][key]
            b,d,training[arm] = tune(x['bag'],x['graph']-x['bag'],train['targets'][target],valid,folds)
            models[arm] = {'inventory':b,'edge':d}
            results[arm] = {}
            for panel,block in blocks.items():
                scores = {}
                for method,h in d.items():
                    rows,scores[method] = panel_result(block,target,key,b,h)
                    atomic_json(out/f'{arm}_{panel}_{method}_losses.json',rows)
                selected = scores['TRAIN_selected']
                results[arm][panel] = scores
                print(arm,panel,training[arm]['edge_selected'],selected['correct_beats_both'],
                      '/',selected['rows'],selected['pass'],flush=True)
    torch.save(models,out/'fit.pt')
    atomic_json(out/'fit.json',training)
    atomic_json(out/'summary.json',{'results':results,'seconds':time.monotonic()-started})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for n in ('cache','confirmation','out'):
        p.add_argument(n,type=Path)
    run(**vars(p.parse_args()))

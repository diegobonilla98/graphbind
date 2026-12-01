"""Test whether correlated TRAIN residuals mask binding under raw reconstruction error."""
import argparse
from pathlib import Path
import shutil
import time

import torch

from experiments.fit_nla_binding_residual import evaluate, field_parts, score_pass
from experiments.probe_nla_spatial import read
from graphbind.image_data import atomic_json, image_sha256

SHRINKAGE = .25


@torch.inference_mode()
def run(cache, out):
    start = time.monotonic()
    torch.set_num_threads(8)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    protocol = read(cache/'cache_protocol.json')
    receipts = read(cache/'cache_complete.json')['sha256']
    for key, digest in receipts.items():
        if image_sha256(cache/f'{key}.pt') != digest:
            raise ValueError(f'Readout cache changed at {key}')
    atomic_json(out/'protocol.json',{'inputs_sha256':receipts,'shrinkage':SHRINKAGE,
        'method':'Take the TRAIN-only channel covariance of target minus frozen bag after subtraction of the '
                 'TRAIN mean residual at each patch. Use one regularized inverse covariance at every patch. '
                 'Each original patch and channel remains present. Predictions and the fine scale stay frozen. '
                 'No tuning on either evaluation panel. The raw and diagonal scores are in the prior fit.',
        'criteria':'Both paired lower bounds above zero plus strict majority against both controls. '
                   'Also require a positive paired lower bound vs graph with only the tested edges omitted '
                   'when available. A pass changes the reward metric, without claiming a raw MSE gain.'})
    train = torch.load(cache/'train.pt',weights_only=True,map_location='cpu',mmap=True)
    residual = train['targets']-train['pred']['bag']
    residual = (residual-residual.mean(0)).flatten(0,1)
    covariance = residual.T@residual / residual.shape[0]
    spectrum, vectors = torch.linalg.eigh(covariance)
    ridge = SHRINKAGE*covariance.diag().mean()
    precision = (spectrum.clamp_min(0)+ridge).reciprocal()
    precision /= precision.mean()
    transform = vectors*precision.sqrt()
    torch.save({'transform':transform,'precision':precision,'ridge':ridge},out/'metric.pt')
    fine = protocol['fine_reference']['within_region']
    result = {}
    max_cost_delta = 0.
    for name in ('reviewed_instances','emitted_graph_transfer','reviewed_instances_fixed'):
        data = torch.load(cache/f'{name}.pt',weights_only=True,map_location='cpu',mmap=True)
        bag = data['pred']['bag']
        y = data['targets']
        raw = {'bag':bag} | {arm:bag+fine*field_parts(pred-bag)['within_region']
                              for arm,pred in data['pred'].items() if arm!='bag'}
        transformed = {k:(v-y)@transform for k,v in raw.items()}
        base = (data['mean']-y)@transform
        rows, summary = evaluate(data | {'pred':transformed, 'mean':base, 'targets':torch.zeros_like(y)},
                                 {},0.,1.,precomputed=True)
        # Independent quadratic-form replay on every bag, correct, and foil tensor.
        metric = (vectors*precision)@vectors.T
        for arm in raw:
            e = raw[arm]-y
            direct = ((e@metric)*e).sum((1,2),dtype=torch.float64)
            observed = torch.tensor([r[arm] for r in rows],dtype=torch.float64)
            delta = float(((direct-observed).abs()/observed).max())
            max_cost_delta = max(max_cost_delta,delta)
        result[name] = summary | {'pass':bool(score_pass(summary))}
        atomic_json(out/f'{name}_losses.json',rows)
        print(name,'wins vs both',summary['correct_beats_both'],'/',summary['rows'],
              'FVE points vs bag/wrong',100*summary['graph_minus_bag']['estimate'],
              100*summary['graph_minus_foil']['estimate'],flush=True)
    if max_cost_delta>1e-5:
        raise ValueError(f'Full covariance loss disagrees with direct quadratic-form replay ({max_cost_delta})')
    atomic_json(out/'summary.json',{'results':result,'max_quadratic_replay_relative_delta':max_cost_delta,
        'weight_range':[float(precision.min()),float(precision.max())],'time_seconds':time.monotonic()-start})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))

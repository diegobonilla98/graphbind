"""Calibrate the edge contribution for the covariance-weighted loss on TRAIN only."""
import argparse
from pathlib import Path
import shutil

import torch

from experiments.fit_nla_binding_residual import BANDS, evaluate, field_parts, score_pass
from experiments.probe_nla_spatial import read
from graphbind.image_data import atomic_json, image_sha256


def compute_terms(residual, parts, transform):
    r = residual @ transform
    terms = {}
    for name,value in parts.items():
        x = value@transform
        terms[name] = {'dot':(r*x).sum((1,2),dtype=torch.float64),
                       'norm':x.square().sum((1,2),dtype=torch.float64)}
    return terms


def estimate(dot, norm):
    return (dot/norm.clamp_min(1e-12)).clamp_min(0)


@torch.inference_mode()
def run(cache, whitening, out):
    torch.set_num_threads(8)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    files = read(cache/'cache_complete.json')['sha256']
    metric_path = whitening/'metric.pt'
    if files != read(whitening/'protocol.json')['inputs_sha256']:
        raise ValueError('Metric training cohort differs from the approved input cache')
    for key,digest in files.items():
        if image_sha256(cache/f'{key}.pt') != digest:
            raise ValueError(f'Frozen readout cache changed at {key}')
    atomic_json(out/'protocol.json', {'readout_sha256':files,'metric_sha256':image_sha256(metric_path),
        'selection':'Compare the frozen fine scale, fitted within-region scale, and three independently '
                    'fitted band scales. Fit by positive least squares on saved TRAIN graph and target pairs. '
                    'Pick a scale family by TRAIN leave-one-family-out loss, conditional on fixed metric.',
        'metrics':'Raw activation MSE and previously frozen covariance-weighted activation MSE. '
                  'Apply the same coefficients to correct, wrong and edge-deletion conditions.'})
    transform = torch.load(metric_path,weights_only=True,map_location='cpu')['transform']
    train = torch.load(cache/'train.pt',weights_only=True,mmap=True,map_location='cpu')
    fine = read(cache/'cache_protocol.json')['fine_reference']
    parts = field_parts(train['pred']['graph']-train['pred']['bag'])
    terms = compute_terms(train['targets']-train['pred']['bag'],parts,transform)
    oof, full = {}, {}
    for name,values in terms.items():
        dot, norm = values['dot'], values['norm']
        oof[name] = estimate(dot.sum()-dot,norm.sum()-norm)
        full[name] = float(estimate(dot.sum(),norm.sum()))
    arms = {'frozen_fine':fine, 'train_fine':dict.fromkeys(BANDS,0.)|{'within_region':full['within_region']},
            'train_all':full}
    leave_one_out = {'frozen_fine':fine, 'train_fine':dict.fromkeys(BANDS,0.)|{'within_region':oof['within_region']},
                     'train_all':oof}
    train_base = float(((train['targets']-train['mean'])@transform).square().sum(dtype=torch.float64))
    gains = {arm:sum(float((k*(2*terms[band]['dot']-k*terms[band]['norm'])).sum())
                     for band,k in scales.items())/train_base for arm,scales in leave_one_out.items()}
    selected = max(gains,key=gains.get)
    atomic_json(out/'fit.json', {'train_LEAVE_FAMILY_OUT_gain_over_bag':gains,'coefficients':arms,'primary':selected})
    results = {}
    for name in ('reviewed_instances','emitted_graph_transfer','reviewed_instances_fixed'):
        data = torch.load(cache/f'{name}.pt',weights_only=True,mmap=True,map_location='cpu')
        bag = data['pred']['bag']
        y = data['targets']
        fields = {k:field_parts(v-bag) for k,v in data['pred'].items() if k!='bag'}
        results[name] = {}
        for arm,scales in arms.items():
            pred = {'bag':bag} | {k:bag+sum(d[band]*scales[band] for band in BANDS) for k,d in fields.items()}
            whitened = {k:(v-y)@transform for k,v in pred.items()}
            scores = {}
            for metric, block in (('raw',data | {'pred':pred}),
                ('whitened', data | {'targets':torch.zeros_like(y),'pred':whitened,'mean':(data['mean']-y)@transform})):
                rows, summary = evaluate(block,{},0.,1.,precomputed=True)
                scores[metric] = summary | {'pass':bool(score_pass(summary))}
                atomic_json(out/f'{name}_{arm}_{metric}_losses.json',rows)
            results[name][arm] = scores
        main = results[name][selected]['whitened']
        print(name,selected,'correct vs both',main['correct_beats_both'],'/',main['rows'],'passed',main['pass'],flush=True)
    atomic_json(out/'summary.json',{'primary':selected,'results':results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('cache','whitening','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))

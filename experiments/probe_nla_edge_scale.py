"""Fit one nonnegative edge residual scale using the saved TRAIN pairs."""
import argparse
from math import fsum, isclose
from pathlib import Path
import shutil
import time

import torch

from experiments.probe_nla_same_decoder import result_for
from experiments.probe_nla_spatial import archived, read, variant
from experiments.probe_nla_spatial_transfer import decode
from experiments.train_nla_natural import CACHE, ROOT
from experiments.train_relational_residual import load_model
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_evaluation import feature_for


def fit_scale(rows):
    dot = fsum(row['alignment'] for row in rows)
    energy = fsum(row['edge_energy'] for row in rows)
    return max(0., dot / energy) if energy > 0. else 0.


def residual_gain(terms, scale):
    return 2 * scale * terms['alignment'] - scale**2 * terms['edge_energy']


def apply_scale(row, scale):
    result = dict(row)
    for key, terms in row['edge_updates'].items():
        result[key] = row['bag'] - residual_gain(terms, scale)
    return result


@torch.no_grad()
def collect_training(source, transfer, intervention, out):
    protocol = read(intervention/'protocol.json')
    for name,digest in protocol['source_hashes'].items():
        assert image_sha256(source/name) == digest
    pretrained = CACHE/'supervised_initialization.pt'
    assert image_sha256(pretrained) == protocol['checkpoint_sha256']
    assert image_sha256(transfer/'calibration.pt') == protocol['calibration_sha256']
    selection = read(source/'selection.json')
    warm = archived(source,'warm',selection['warm'],1)
    assert {r['family'] for r in warm}.isdisjoint(row['source_group'] for row in selection['held'])
    assert {r['image_sha256'] for r in warm}.isdisjoint(
        row['provenance']['image_sha256'] for row in selection['held'])
    checkpoint = torch.load(transfer/'calibration.pt',map_location='cpu',weights_only=True)
    baseline = torch.load(source/'initial.pt',map_location='cpu',mmap=True,weights_only=True)
    mean = checkpoint['train_mean']
    assert torch.equal(mean, baseline['target_mean'].reshape(144,-1))
    graph_scale = checkpoint['scales']['graph']
    assert graph_scale == protocol['frozen_graph_scale']
    normalizer = baseline['target_scale']**2
    checks = read(intervention/'verification.json')['checks']
    held_hashes = {name:image_sha256(intervention/name) for name in checks}
    assert held_hashes == {name:info['sha256'] for name,info in checks.items()}
    atomic_json(out/'protocol.json',{'source_hashes':protocol['source_hashes'],'checkpoint':protocol['checkpoint_sha256'],
        'inventory_calibration':protocol['calibration_sha256'],'frozen_graph_scale':graph_scale,
        'fit': 'One nonnegative least-squares scale on all saved warm TRAIN attempts. Invalid attempts have zero edge update. '
               'Reference and wrong edges use the same scale. The fixed-node-wire arm inherits the canonical scale.',
        'held': 'Analytic replay of materialized edge terms from the existing same-decoder intervention.',
        'held_error_receipts':held_hashes})
    model = load_model(read(ROOT/'configs/relational_reset.json'),pretrained)
    assert model.contract.fingerprint() == read(source/'contract.json')['native']
    y = torch.stack([feature_for(row,CACHE,model.contract).levels[0].float() for row in selection['warm']])
    torch.testing.assert_close(y.mean(0),mean,atol=2e-6,rtol=2e-6)
    full = [variant(row,'graph') for row in warm]
    inventory = [variant(row,'bag') for row in warm]
    predicted = decode(model,full+inventory,'graph')
    rows = []
    for i,(row,graph,bag) in enumerate(zip(warm,full,inventory,strict=True)):
        inventory_prediction = mean if bag is None else mean + graph_scale*(predicted[bag]-mean)
        graph_prediction = mean if graph is None else mean + graph_scale*(predicted[graph]-mean)
        delta = graph_prediction.double()-inventory_prediction.double()
        residual = y[i].double()-inventory_prediction.double()
        rows.append({'id':row['id'],'family':row['family'],'image_sha256':row['image_sha256'],
                     'valid':graph is not None,'edge_update_nonzero':bool(torch.count_nonzero(delta)),
                     'base':float((y[i].double()-mean.double()).square().sum()/normalizer),
                     'inventory_loss':float(residual.square().sum()/normalizer),
                     'alignment':float((residual*delta).sum()/normalizer),
                     'edge_energy':float(delta.square().sum()/normalizer)})
    atomic_json(out/'train_edge_terms.json',rows)
    return rows


def run(source, transfer, intervention, out):
    started = time.monotonic()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    torch.set_num_threads(6)
    train = collect_training(source,transfer,intervention,out)
    alpha = fit_scale(train)
    train_base = fsum(row['base'] for row in train)
    dot = fsum(row['alignment'] for row in train)
    energy = fsum(row['edge_energy'] for row in train)
    loo = [max(0., (dot-row['alignment'])/(energy-row['edge_energy']))
           if energy > row['edge_energy'] else 0. for row in train]
    calibration = {'scale':alpha,'alignment_sum':dot,'edge_energy_sum':energy,
        'train_attempts':len(train),'valid_attempts':sum(row['valid'] for row in train),
        'nonzero_edge_updates':sum(row['edge_update_nonzero'] for row in train),
        'train_gain_over_inventory_fve_at_unit_scale':fsum(residual_gain(row,1.) for row in train)/train_base,
        'train_gain_over_inventory_fve_at_fit_scale':fsum(residual_gain(row,alpha) for row in train)/train_base,
        'warm_loo_edge_scale_gain_over_inventory_fve':fsum(residual_gain(row,a) for row,a in zip(train,loo,strict=True))/train_base}
    atomic_json(out/'calibration.json',calibration)
    print(f'Fitted TRAIN edge scale {alpha:.8f} on {len(train)} attempts',flush=True)
    results = {}
    for wire in ('canonical','fixed_node_wire'):
        cohort = {}
        for group in ('reference','joint','verified'):
            original = read(intervention/f'{wire}_{group}_errors.json')
            wrong = 'foil' if group=='verified' else 'reversed'
            assert all(isclose(apply_scale(row,1.)[k],row[k],abs_tol=2e-6)
                       for row in original for k in ('graph',wrong))
            updated = [apply_scale(row,alpha) for row in original]
            result = result_for(updated)
            result['correct_beats_both'] = sum(
                row['graph']+1e-8 < min(row['bag'],row[wrong]) for row in updated)
            result['uncalibrated'] = result_for(original)
            cohort[group] = result
            atomic_json(out/f'{wire}_{group}_errors.json',updated)
        results[wire] = cohort
    atomic_json(out/'summary.json',results | {'calibration':calibration,'elapsed_seconds':time.monotonic()-started})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('source','transfer','intervention','out'):
        parser.add_argument(field,type=Path)
    run(**vars(parser.parse_args()))

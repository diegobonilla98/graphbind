"""Test whether graph edge residuals transfer at different spatial scales."""
import argparse
from itertools import chain
from math import fsum, isclose
from pathlib import Path
import shutil
import time

import torch

from experiments.probe_nla_edge_scale import fit_scale, residual_gain
from experiments.probe_nla_same_decoder import cases_for, result_for
from experiments.probe_nla_spatial import archived, read, variant
from experiments.probe_nla_spatial_transfer import decode
from experiments.train_nla_natural import CACHE, ROOT
from experiments.train_relational_residual import load_model
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_evaluation import feature_for

BANDS = ('image_mean', 'coarse_regions', 'within_region')
SEED_FOLDS = 4


def spatial_bands(field):
    """Orthogonal projections on a raster of 12x12 native cells."""
    grid = field.reshape(3,4,3,4,-1)
    regions = grid.mean(dim=(1,3),keepdim=True)
    global_mean = regions.mean(dim=(0,2),keepdim=True)
    return dict(zip(BANDS, (global_mean.expand_as(grid), (regions-global_mean).expand_as(grid),
                            grid-regions), strict=True))


def projected_terms(residual, delta, norm):
    residual_parts, delta_parts = spatial_bands(residual), spatial_bands(delta)
    terms = {band:{'alignment':float((residual_parts[band]*delta_parts[band]).sum()/norm),
                   'edge_energy':float(delta_parts[band].square().sum()/norm)} for band in BANDS}
    for k,exact in [('alignment',(residual*delta).sum()),('edge_energy',delta.square().sum())]:
        assert isclose(fsum(t[k] for t in terms.values()),float(exact/norm),abs_tol=1e-12)
    return terms


def fit_models(rows):
    """Fit the pooled scalar and three nonnegative band gains on TRAIN only."""
    scalar = fit_scale([{'alignment':fsum(r['bands'][k]['alignment'] for k in BANDS),
                         'edge_energy':fsum(r['bands'][k]['edge_energy'] for k in BANDS)} for r in rows])
    return {'scalar':dict.fromkeys(BANDS,scalar),
            'spatial_bands':{k:fit_scale([r['bands'][k] for r in rows]) for k in BANDS}}


def band_gain(terms, scales):
    return fsum(residual_gain(terms[band], scales[band]) for band in BANDS)


def prediction(message, values, center, scale):
    return center if message is None else center + scale*(values[message]-center)


def calculate(cases, values, targets, center, base_scale, norm):
    result = []
    for case,y in zip(cases,targets,strict=True):
        b = prediction(case['bag'],values,center,base_scale)
        residual = y.double()-b.double()
        alternatives = {}
        for name,message in case.items():
            if name == 'bag':
                continue
            delta = prediction(message,values,center,base_scale).double()-b.double()
            alternatives[name] = projected_terms(residual,delta,norm)
        result.append({'edge_bands':alternatives,'bag':float(residual.square().sum()/norm),
                       'base':float((y.double()-center.double()).square().sum()/norm)})
    return result


def held_result(records, scales):
    updated = []
    for row in records:
        output = {key:value for key,value in row.items() if key != 'edge_bands'}
        for scope,terms in row['edge_bands'].items():
            output[scope] = row['bag']-band_gain(terms,scales)
        updated.append(output)
    result = result_for(updated)
    wrong = 'foil' if 'foil' in updated[0] else 'reversed'
    result['correct_beats_both'] = sum(r['graph']+1e-8<min(r['bag'],r[wrong]) for r in updated)
    return updated,result


@torch.no_grad()
def run(source, transfer, intervention, scalar_run, panel_run, out):
    start = time.monotonic()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    torch.set_num_threads(6)
    contract = read(intervention/'protocol.json')
    scalar_fit = read(scalar_run/'calibration.json')
    for name,digest in contract['source_hashes'].items():
        assert image_sha256(source/name)==digest
    pretrained = CACHE/'supervised_initialization.pt'
    assert image_sha256(pretrained)==contract['checkpoint_sha256']
    assert image_sha256(transfer/'calibration.pt')==contract['calibration_sha256']
    assert image_sha256(panel_run/'protocol.json')==contract['review_protocol_sha256']
    warm_select,held_select = (read(source/'selection.json')[k] for k in ('warm','held'))
    warm = archived(source,'warm',warm_select,1)
    held = {name:archived(source,f'held_{name}',held_select,2) for name in ('reference','joint')}
    panel = read(panel_run/'protocol.json')['review']
    verified = [held['reference'][2*r['index']+r['draw']] for r in panel]
    assert all(row['message']==review['primary'] and row['image_sha256']==review['image_sha256']
               for row,review in zip(verified,panel,strict=True))
    for key in ('family','image_sha256'):
        assert {r[key] for r in warm}.isdisjoint(r[key] for r in held['reference'])
    scalar_protocol = read(scalar_run/'protocol.json')
    for name,digest in scalar_protocol['held_error_receipts'].items():
        assert image_sha256(intervention/name)==digest
    atomic_json(out/'protocol.json',{'source':contract['source_hashes'],'decoder':contract['checkpoint_sha256'],
         'inventory_calibration':contract['calibration_sha256'],'review':contract['review_protocol_sha256'],
         'held_error_receipts':scalar_protocol['held_error_receipts'],
         'fit': 'Three disjoint orthogonal spatial bands. Fit one nonnegative slope per band by TRAIN MSE. '
                'Compare with the prior shared scalar and zero edges. Freeze the original inventory and graph decoder. '
                'The same canonical TRAIN scales apply to saved and wrong bindings and to both input formats.',
         'bands':BANDS,'warm_crossfit_folds':SEED_FOLDS})
    old = torch.load(transfer/'calibration.pt',map_location='cpu',weights_only=True)
    original = torch.load(source/'initial.pt',map_location='cpu',mmap=True,weights_only=True)
    center = old['train_mean']
    assert torch.equal(center,original['target_mean'].reshape(144,-1))
    base_scale = old['scales']['graph']
    assert base_scale==contract['frozen_graph_scale']
    norm = original['target_scale']**2
    model = load_model(read(ROOT/'configs/relational_reset.json'),pretrained)
    assert model.contract.fingerprint()==read(source/'contract.json')['native']

    def targets(selection):
        return torch.stack([feature_for(r,CACHE,model.contract).levels[0].float() for r in selection])

    train_y, held_y = targets(warm_select),targets(held_select)
    torch.testing.assert_close(train_y.mean(0),center,atol=2e-6,rtol=2e-6)
    warm_cases = [{'graph':variant(r,'graph'),'bag':variant(r,'bag')} for r in warm]
    train_values = decode(model,[r['graph'] for r in warm_cases]+[r['bag'] for r in warm_cases],'graph')
    train = [{'id':r['id'],'family':r['family'],'base':measure['base'],'bag':measure['bag'],
              'bands':measure['edge_bands']['graph']} for r,measure in zip(
                  warm,calculate(warm_cases,train_values,train_y,center,base_scale,norm),strict=True)]
    del train_values
    atomic_json(out/'train_terms.json',train)
    scales = fit_models(train)
    assert isclose(scales['scalar'][BANDS[0]],scalar_fit['scale'],abs_tol=2e-6)
    folds = [[r for i,r in enumerate(train) if i%SEED_FOLDS==k] for k in range(SEED_FOLDS)]
    oof = {arm:[] for arm in scales}
    for idx,fold in enumerate(folds):
        local = fit_models(list(chain.from_iterable(f for i,f in enumerate(folds) if i!=idx)))
        for arm in scales:
            oof[arm].extend(band_gain(r['bands'],local[arm]) for r in fold)
    fit = {'scales':scales,'TRAIN_cv_gain_over_inventory_fve':
           {k:fsum(v)/fsum(r['base'] for r in train) for k,v in oof.items()}}
    atomic_json(out/'calibration.json',fit)
    print(fit,flush=True)

    cases = held | {'verified':verified}
    y = {name:held_y.repeat_interleave(2,dim=0) for name in held}
    y['verified'] = held_y[[r['index'] for r in panel]]
    output = {}
    for wire in ('canonical','fixed_node_wire'):
        locked = wire=='fixed_node_wire'
        comp = {name:cases_for(rows,panel if name=='verified' else None,locked)
                for name,rows in cases.items()}
        if locked:
            messages = list(chain.from_iterable(c.values() for group in comp.values() for c in group))
        else:
            messages = [variant(r,'graph') for r in warm+held['reference']+held['joint']]
            messages += [variant(r,'reverse') for rows in held.values() for r in rows]
            messages += [row['edited'] for row in panel]
            messages += [c['bag'] for group in comp.values() for c in group]
        values = decode(model,messages,'graph',serialized=locked)
        output[wire] = {}
        for name,rows in comp.items():
            old_rows = read(intervention/f'{wire}_{name}_errors.json')
            measures = calculate(rows,values,y[name],center,base_scale,norm)
            replay_delta = 0.
            for old_row,measure in zip(old_rows,measures,strict=True):
                replay_delta = max(replay_delta,abs(old_row['bag']-measure['bag']))
                for scope,terms in measure['edge_bands'].items():
                    for k in ('alignment','edge_energy'):
                        replay_delta = max(replay_delta,abs(old_row['edge_updates'][scope][k]-
                                                            fsum(t[k] for t in terms.values())))
            assert replay_delta < .002
            combined = [{k:r[k] for k in ('id','family','valid','changed')} | m
                        for r,m in zip(old_rows,measures,strict=True)]
            atomic_json(out/f'{wire}_{name}_terms.json',combined)
            block = {'unit_scale_replay_max_abs':replay_delta}
            for arm,weights in scales.items():
                scored,block[arm] = held_result(combined,weights)
                atomic_json(out/f'{wire}_{name}_{arm}_errors.json',scored)
            block['band_only_diagnostics'] = {
                band:held_result(combined,{k:scales['spatial_bands'][k] if k==band else 0. for k in BANDS})[1]
                for band in BANDS}
            output[wire][name]=block
        del values
    atomic_json(out/'summary.json',output | {'fit':fit,'seconds':time.monotonic()-start})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('source','transfer','intervention','scalar_run','panel_run','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))

"""Fit matched residuals after freezing a location-only prediction."""
from hashlib import sha256
import json
import time

import torch

from experiments.calibrate_relational_target import SEED
from experiments.prepare_scoped_role_readout import DESTINATION
from experiments.probe_psg_spatial_factors import errors, residual_gram, weights
from experiments.probe_scoped_role_readout import ALPHAS, direct_errors, normalized_targets, scoped_kernels
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval
from graphbind.schema import SceneGraph

AMPLITUDES = (0., .125, .25, .5, 1.)


def fold_indices(fit: torch.Tensor, folds: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(fit[folds[fit]!=fold],fit[folds[fit]==fold]) for fold in sorted(set(folds[fit].tolist()))]


def subtract_crossfit_baseline(location, fit, folds, alpha):
    """Map fitted image targets to errors from out-of-fold location predictions."""
    local_index = {index:i for i,index in enumerate(fit.tolist())}
    residual = torch.eye(len(fit),dtype=torch.float64)
    for fit_fold, held_fold in fold_indices(fit,folds):
        columns = torch.tensor([local_index[i] for i in fit_fold.tolist()])
        rows = torch.tensor([local_index[i] for i in held_fold.tolist()])
        residual[rows[:,None],columns[None,:]] -= weights(location,fit_fold,held_fold,alpha)
    return residual


def select_branch(gram, location, target, folds, fit, anchor_alpha):
    totals = {(alpha,amp):0. for alpha in ALPHAS for amp in AMPLITUDES}
    for tr, dev in fold_indices(fit,folds):
        base = weights(location,tr,dev,anchor_alpha)
        residual = subtract_crossfit_baseline(location,tr,folds,anchor_alpha)
        for alpha in ALPHAS:
            addition = weights(gram,tr,dev,alpha)@residual
            for amp in AMPLITUDES:
                totals[alpha,amp] += errors(base+amp*addition,target,tr,dev).sum().item()
    best = min(totals,key=lambda pair:(totals[pair],pair[1],pair[0]))
    return best, [{ 'alpha':a, 'amplitude':amp, 'mse_sum':total} for (a,amp),total in totals.items()]


def compare(target_values, rows, foils, kernels, train_count, transfer_count,
            branches=('location','interaction'), role_positions=None):
    target = residual_gram(target_values)
    fit = torch.arange(train_count)
    held = torch.arange(train_count,len(rows))
    query_foil = torch.arange(len(rows),len(rows)+len(foils))
    positions = list(range(transfer_count,len(held))) if role_positions is None else role_positions
    role_ids = held[positions]
    folds = torch.tensor([int.from_bytes(sha256(r['source_group'].encode()).digest()[:4],'big')%4
                          for r in rows[:train_count]])
    location = kernels['location']
    cv = {alpha:sum(errors(weights(location,tr,dev,alpha),target,tr,dev).sum().item()
                   for tr,dev in fold_indices(fit,folds)) for alpha in ALPHAS}
    anchor_alpha = min(cv,key=cv.get)
    base = weights(location,fit,held,anchor_alpha)
    base_foil = weights(location,fit,query_foil,anchor_alpha)
    if not torch.equal(base[positions],base_foil):
        raise ValueError('Foils must leave the location prediction identical')
    residual = subtract_crossfit_baseline(location,fit,folds,anchor_alpha)
    metrics = {}
    results = {'frozen_location':direct_errors(base,target_values,fit,held)}
    foil_results = {'frozen_location':results['frozen_location'][positions]}
    for scope in branches:
        gram = kernels[scope]
        (alpha,amp), branch_cv = select_branch(gram,location,target,folds,fit,anchor_alpha)
        coef = base+amp*(weights(gram,fit,held,alpha)@residual)
        cf_coef = base_foil+amp*(weights(gram,fit,query_foil,alpha)@residual)
        results[scope] = direct_errors(coef,target_values,fit,held)
        foil_results[scope] = direct_errors(cf_coef,target_values,fit,role_ids)
        metrics[scope] = {'alpha':alpha,'residual_amplitude':amp,'train_cv':branch_cv}
    baseline = target.diag()[held].tolist()
    records = [dict(family=r['source_group'],id=r['id'],baseline=baseline[i],
                    **{f'{scope}_error':values[i].item() for scope,values in results.items()})
               for i,r in enumerate(rows[train_count:train_count+transfer_count])]
    den = sum(r['baseline'] for r in records)
    for scope, values in results.items():
        metrics.setdefault(scope,{})
        paired = [r | {'gain_frozen':r['frozen_location_error']-r[f'{scope}_error'],
                       'gain_location_residual':r['location_error']-r[f'{scope}_error']} for r in records]
        roles = []
        for i,(position,foil) in enumerate(zip(positions,foils,strict=True)):
            row = rows[train_count+position]
            correct, wrong = values[position].item(),foil_results[scope][i].item()
            margin = wrong-correct
            roles.append(dict(family=row['source_group'],id=row['id'],predicate=foil['predicate'],
                              actual_error=correct,foil_error=wrong,margin=margin,total=1,
                              correct=.5 if abs(margin)<=1e-10 else float(margin>0)))
        metrics[scope] |= {'fve':1-sum(r[f'{scope}_error'] for r in records)/den,
                           'vs_frozen_location':family_interval(paired,'gain_frozen','baseline',SEED,10000),
                           'vs_location_residual':family_interval(paired,'gain_location_residual','baseline',SEED,10000),
                           'role_accuracy':family_interval(roles,'correct','total',SEED,10000),
                           'roles':roles}
    return {'anchor_ridge':anchor_alpha,'anchor_train_cv':cv,'scopes':metrics,'records':records}


def run() -> dict:
    path = DESTINATION/'crossfit_residual_result.json'
    if path.exists():
        raise FileExistsError(f'Retain the completed diagnostic at {path}')
    started = time.monotonic()
    split = json.loads((DESTINATION/'protocol.json').read_text())['splits']
    review = json.loads((DESTINATION/'visual_decisions.json').read_text())['reviews']
    candidate = {r['id']:r for r in json.loads((DESTINATION/'review_candidates.json').read_text())}
    roles = [r for r in split['review'] if review[r['id']]['decision']=='accepted']
    rows = split['train']+split['transfer']+roles
    foils = [candidate[r['id']] for r in roles]
    train_count = len(split['train'])
    graphs = [SceneGraph.model_validate(r['graph']) for r in rows]
    wrong = [SceneGraph.model_validate(r['wrong_graph']) for r in foils]
    kernels = scoped_kernels(graphs,wrong,train_count)
    targets, contract = normalized_targets(rows,train_count)
    result = {'targets':{key:compare(target,rows,foils,kernels,train_count,len(split['transfer']))
                         for key,target in targets.items()},
              'contract':contract,'seconds':time.monotonic()-started,
              'scope':'Exploratory replay of the locked GQA panel after the primary readout. Both fitted branches use '
                      'the same frozen location prediction and the same residuals from cross-fitted TRAIN predictions. '
                      'Nested TRAIN-family folds choose ridge penalty and residual amplitude. Zero is allowed.'}
    atomic_json(path,result)
    return result


if __name__ == '__main__':
    torch.set_num_threads(5)
    result = run()
    print(json.dumps({target:{scope:{key:view.get(key) for key in (
        'fve','residual_amplitude','vs_location_residual','role_accuracy')}
        for scope,view in values['scopes'].items()} for target,values in result['targets'].items()},indent=2))

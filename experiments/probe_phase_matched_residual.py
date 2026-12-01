"""Fit a cross-validated graph role residual to the exact paired activation contrast."""
import json
import time

import torch

from experiments.probe_phase_matched_handover import CONDITION, DESTINATION, ci
from experiments.probe_physical_handover import RIDGE, grams, normalized_gram, symbol_views
from experiments.probe_psg_spatial_factors import errors, graph_kernel, weights
from graphbind.image_data import atomic_json
from graphbind.schema import SceneGraph


def pair_matrix(rows):
    key = sorted({(r['family'],r['position']) for r in rows})
    indexes = {(r['family'],r['position'],r['holder']):i for i,r in enumerate(rows)}
    matrix = torch.zeros((len(key),len(rows)),dtype=torch.float64)
    for i,(family,position) in enumerate(key):
        matrix[i,indexes[family,position,'right']] = 1.
        matrix[i,indexes[family,position,'left']] = -1.
    return [family for family,_ in key],matrix


def fit_amplitude(channels, diffs, families, held_family, row_families):
    dot, length = 0.,0.
    for inner in sorted(set(families)-{held_family}):
        estimate = diffs[[f!=inner and f!=held_family for f in families]].mean(0)
        selected = diffs[[f==inner for f in families]]
        inner_fit = torch.tensor([i for i,f in enumerate(row_families) if f not in (held_family,inner)])
        gram = normalized_gram(channels,inner_fit)
        product = gram@estimate
        dot += float((selected@product).sum())
        length += float(estimate@product)*len(selected)
    amplitude = max(0.,min(1.,dot/max(length,1e-15)))
    return amplitude, dot, length


def blind_weights(views, fit, query):
    kernel = graph_kernel([views[i]['actor_blind'] for i in fit],[views[i]['actor_blind'] for i in query])
    return weights(kernel,torch.arange(len(fit)),torch.arange(len(fit),len(fit)+len(query)),RIDGE)


def fit_residual_direction(channels, diffs, pair_groups, row_groups, held_group, views):
    """Estimate actor changes after subtracting strictly out-of-family blind predictions."""
    labels = sorted(set(pair_groups)-{held_group})
    size = len(row_groups)

    def indices(groups):
        return torch.tensor([i for i,group in enumerate(row_groups) if group in groups])

    def blind_residual(group, donors):
        query,train = indices({group}),indices(donors)
        residual = torch.zeros((len(query),size),dtype=torch.float64)
        residual[:,train] = -blind_weights(views,train,query)
        residual[torch.arange(len(query)),query] = 1.
        local_pairs = diffs[[label==group for label in pair_groups]][:,query]
        return local_pairs@residual

    def direction(donors):
        return torch.cat([blind_residual(group,donors-{group}) for group in sorted(donors)]).mean(0)

    outer = set(labels)
    dot,length = 0.,0.
    for validation in labels:
        donors = outer-{validation}
        train = indices(donors)
        estimate = direction(donors)
        actual = blind_residual(validation,donors)
        gram = normalized_gram(channels,train)
        product = gram@estimate
        dot += float((actual@product).sum())
        length += float(estimate@product)*len(actual)
    amplitude = max(0.,min(1.,dot/max(length,1e-15)))
    estimate = direction(outer)
    if torch.count_nonzero(estimate[indices({held_group})]):
        raise ValueError('Actor fit read a held family activation')
    return amplitude, dot, length, estimate


def compare(rows, values, *, residualize_location=False):
    channels = grams(values)
    pair_families,diffs = pair_matrix(rows)
    row_families = [r['family'] for r in rows]
    views = [symbol_views(SceneGraph.model_validate_json(r['graph'])) for r in rows]
    pair_records, score_records, fits = [],[],[]
    for family in sorted(set(pair_families)):
        fit = torch.tensor([i for i,r in enumerate(rows) if r['family']!=family])
        held = torch.tensor([i for i,r in enumerate(rows) if r['family']==family])
        target = normalized_gram(channels,fit)
        if residualize_location:
            amplitude, dot, norm, direction = fit_residual_direction(channels,diffs,pair_families,
                                                                     row_families,family,views)
        else:
            amplitude, dot, norm = fit_amplitude(channels,diffs,pair_families,family,row_families)
            direction = diffs[[f!=family for f in pair_families]].mean(0)
        fits.append({'family':family,'amplitude':amplitude,'inner_dot':dot,'inner_norm':norm})
        blind = blind_weights(views,fit,held)
        sign = torch.tensor([1 if ('holder side','right') in views[i]['bound'] else -1 for i in held])
        base_mean = torch.full((len(held),len(fit)),1/len(fit),dtype=torch.float64)
        correct = blind + sign[:,None]*(amplitude/2)*direction[fit]
        wrong = blind - sign[:,None]*(amplitude/2)*direction[fit]
        full = {k:errors(w,target,fit,held) for k,w in (('train_mean',base_mean),('blind',blind),('bound',correct),('swapped',wrong))}
        for j,i in enumerate(held.tolist()):
            vals = {k:float(v[j]) for k,v in full.items()}
            score_records.append({'family':family,'holder':rows[i]['holder'],'position':rows[i]['position'],
                'errors':vals,'baseline':vals['train_mean'],'bound_fve_numerator':vals['train_mean']-vals['bound'],
                'bound_vs_blind':vals['blind']-vals['bound'],'bound_vs_swapped':vals['swapped']-vals['bound']})
        for pair in diffs[[f==family for f in pair_families]]:
            a = int(torch.nonzero(pair==-1)[0,0]); b = int(torch.nonzero(pair==1)[0,0])
            j = int(torch.nonzero(held==a)[0,0]); k = int(torch.nonzero(held==b)[0,0])
            energy = float(pair@target@pair)
            losses = {}
            for name,coefficients in (('blind',blind),('bound',correct)):
                delta = coefficients[k]-coefficients[j]
                losses[name] = float(delta@target[fit][:,fit]@delta - 2*delta@(target[fit,b]-target[fit,a]) + energy)
            pair_records.append({'family':family,'position':rows[a]['position'],'energy':energy,
                'vs_zero':energy-losses['bound'],'vs_blind':losses['blind']-losses['bound'],'errors':losses})
    return {'fits':fits,'absolute_bound_fve':ci(score_records,'bound_fve_numerator','baseline'),
        'absolute_vs_blind':ci(score_records,'bound_vs_blind','baseline'),
        'absolute_vs_swapped':ci(score_records,'bound_vs_swapped','baseline'),
        'contrast_fve':ci(pair_records,'vs_zero','energy'),'contrast_vs_blind':ci(pair_records,'vs_blind','energy'),
        'paired_errors':pair_records,'absolute_errors':score_records}


def run():
    analysis = DESTINATION/'analysis'
    out = DESTINATION/'crossfit_role_residual.json'
    if out.exists():
        raise FileExistsError(f'Retain the earlier paired residual run at {out}')
    protocol = json.loads((analysis/'protocol.json').read_text())
    rows = protocol['rows']
    tensors = torch.load(analysis/'targets.pt',map_location='cpu',weights_only=True)
    started = time.monotonic()
    conditions = {}
    for condition in CONDITION:
        selected = [i for i,r in enumerate(rows) if r['condition']==condition]
        panels = [rows[i] for i in selected]
        conditions[condition] = {name:compare(panels,tensors[name][selected]) for name in (
            'native_full','contextual_prefill','coarse_rgb','coarse_toy_only','coarse_outer_context')}
    answer = {'conditions':conditions,'seconds':time.monotonic()-started,
        'scope':'Exploratory replay on the same locked panels. Freeze the actor-blind graph predictor. Fit a '
                'shared left/right feature difference entirely from other families. Inner leave-one-family-out '
                'difference residuals choose one amplitude in [0,1], with zero as a valid outcome. '
                'At inference only the canonical graph, including its holder edge, selects the sign.'}
    atomic_json(out,answer)
    return answer


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({c:{k:{name:r[name] for name in ('absolute_bound_fve','absolute_vs_blind','contrast_fve')}
                         for k,r in values.items()} for c,values in result['conditions'].items()},indent=2))

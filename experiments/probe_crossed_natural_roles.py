"""Measure the reward for two simultaneously verified bindings on unchanged natural pixels."""
from collections import Counter, defaultdict
import json
from math import log
from pathlib import Path
import time

import torch

from experiments.calibrate_relational_target import SEED, SOURCE
from experiments.prepare_crossed_natural_roles import OUT, center
from experiments.probe_contextual_role_target import Panel, graph_inputs
from experiments.probe_role_factor_support import build
from experiments.probe_scoped_role_readout import normalized_targets
from experiments.probe_scoped_role_residual import compare
from experiments.probe_vision_encoder_capacity import SPEC
from experiments.probe_vision_encoder_transfer import BRANCHES, collect
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_evaluation import family_interval
from graphbind.schema import SceneGraph


def locked(directory=OUT):
    protocol = json.loads((directory/'protocol.json').read_text())
    review = json.loads((directory/'visual_decisions.json').read_text())
    if set(review)!={str(i) for i in range(1,len(protocol['review'])+1)}:
        raise ValueError('Each plotted source graph needs an explicit visual decision')
    accepted = [row for i,row in enumerate(protocol['review'],1) if review[str(i)]['accepted']]
    if not accepted:
        raise ValueError('No visually confirmed crossed role pairs')
    first = OUT/'protocol.json'
    if directory!=OUT and protocol['fit_protocol_sha256']!=image_sha256(first):
        raise ValueError('Geometry challenge must retain the original fitting cohort')
    fit = protocol['fit'] if directory==OUT else json.loads(first.read_text())['fit']
    held = [r['row'] for r in accepted]
    foils = [SceneGraph.model_validate(r['crossed_graph']) for r in accepted]
    pred = [r['predicate'] for r in accepted]
    panel = Panel('crossed_roles',SOURCE,directory/'protocol.json',fit,held,[],foils,pred,paired=True)
    graph_inputs(panel)
    for r,g in zip(held,foils,strict=True):
        correct = SceneGraph.model_validate(r['graph'])
        for endpoint in ('source','target'):
            if Counter((getattr(edge,endpoint),edge.predicate) for edge in correct.edges)!=Counter(
                    (getattr(edge,endpoint),edge.predicate) for edge in g.edges):
                raise ValueError('A crossed graph changed the per-instance typed degree')
        if correct.nodes!=g.nodes:
            raise ValueError('A crossed graph changed the node and location inventories')
    return panel,accepted,protocol


def relative_box(actor,item):
    ax,ay = center(actor)
    ix,iy = center(item)
    width,height = (max(actor[i+2]-actor[i],1e-5) for i in (0,1))
    item_width,item_height = (max(item[i+2]-item[i],1e-5) for i in (0,1))
    return ((ix-ax)/width,(iy-ay)/height,log(item_width/width),log(item_height/height))


def geometry_control(fit,accepted):
    positives = defaultdict(list)
    for row in fit:
        key = row['provenance']['dataset'],row['fit_role']
        positives[key].extend(relative_box(*p) for p in row['geometry_positive_pairs'])
    stats = {}
    for key,rows in positives.items():
        data = torch.tensor(rows,dtype=torch.float64)
        stats[key] = (data.mean(0),data.var(0,unbiased=False).clamp_min(.01))
    results = []
    for r in accepted:
        a,b,x,y = r['padded_boxes']
        mean,var = stats[(r['source'],r['predicate'])]
        features = torch.tensor([relative_box(k,v) for k,v in ((a,x),(b,y),(a,y),(b,x))],dtype=torch.float64)
        costs = ((features-mean).square()/var).sum(1)
        margin = float(costs[2:].sum()-costs[:2].sum())
        results.append({'id':r['row']['id'],'family':r['row']['source_group'],'predicate':r['predicate'],
            'near':r['near'],'distance_gap':r['distance_gap'],'geometry_margin':margin,
            'distance_correct':.5 if abs(r['distance_gap'])<=1e-10 else float(r['distance_gap']>0),
            'geometry_correct':.5 if abs(margin)<=1e-10 else float(margin>0),'total':1})
    return results, {':'.join(k):{'examples':len(positives[k]),'mean':m.tolist(),'variance':v.tolist()}
                     for k,(m,v) in stats.items()}


def interval(rows,numerator,denominator='total'):
    return family_interval(rows,numerator,denominator,SEED,10000)


def scores_for(values,panel,kernels,geometry):
    n = len(panel.train)
    preds = [{'predicate':p} for p in panel.predicates]
    scores = compare(values,panel.rows,preds,kernels,n,len(panel.transfer),branches=BRANCHES,
                     role_positions=panel.role_positions)
    measured = scores['records']
    role = scores['scopes']['interaction']['roles']
    trials = []
    for m,r,g in zip(measured,role,geometry,strict=True):
        if not m['id']==r['id']==g['id']:
            raise ValueError('Natural role ranking differs from the locked geometry adjudication order')
        trials.append(m | g | {'correct':r['correct'],'swap_margin':r['margin'],
            'bound_vs_blind':m['unbound_interaction_error']-m['interaction_error'],
            'bound_vs_location':m['frozen_location_error']-m['interaction_error'],
            'vs_geometry':r['correct']-g['geometry_correct'],'vs_distance':r['correct']-g['distance_correct']})
    subsets = {'all':trials,'center_near':[r for r in trials if r['near']],
               'center_baseline_wrong':[r for r in trials if r['distance_correct']!=1.],
               'relative_box_baseline_wrong':[r for r in trials if r['geometry_correct']!=1.],
               'holding':[r for r in trials if r['predicate']=='holding'],
               'wearing':[r for r in trials if r['predicate']=='wearing']}
    scores['subset_metrics'] = {key:{
        'sample':len(rows),'model_counts':[sum(r['correct']==c for r in rows) for c in (1,.5,0)],
        **{name:interval(rows,name) for name in ('correct','distance_correct','geometry_correct','vs_geometry','vs_distance')},
        **{name:interval(rows,name,'baseline') for name in ('bound_vs_blind','bound_vs_location','swap_margin')}
    } for key,rows in subsets.items() if rows}
    scores['verified_trials'] = trials
    return scores


def run():
    destination = OUT/'scored'
    destination.mkdir(exist_ok=False)
    started = time.monotonic()
    panel,accepted,original = locked()
    views,projections = build(panel)
    comparisons,fit_stats = geometry_control(panel.train,accepted)
    atomic_json(destination/'precommit.json',{'protocol_sha256':image_sha256(OUT/'protocol.json'),
        'visual_sha256':image_sha256(OUT/'visual_decisions.json'),'ids':[r['id'] for r in comparisons],
        'foil_support':projections,'geometry_fit':fit_stats,
        'scope':'Use the same supplied correct and crossed graph, two matched role-feature controls and '
                'decoder on exact cached Qwen activations and independently extracted DINOv3 7B patches. '
                'Geometry baselines only use center distance or a source- and predicate-specific relative box model '
                'fit to known positives. Published outcomes are selected-panel diagnostics.'})
    atomic_json(destination/'state.json',{'stage':'scoring_qwen'})
    qwen,contract = normalized_targets(panel.rows,len(panel.train))
    targets = {name:scores_for(x,panel,views,comparisons) for name,x in qwen.items()}
    atomic_json(destination/'qwen_result.json',{'scores':targets,'contract':contract})
    del qwen

    dino = destination/'dinov3_7b'
    dino.mkdir()
    registry = {r['provenance']['image_sha256']:Path(r['registered_pixels']) for r in panel.rows}
    patch_cache = collect(SPEC,registry,dino)
    torch.cuda.empty_cache()
    full = torch.stack(list(patch_cache.values())).float().flatten(1)
    count = len(panel.train)
    full -= full[:count].mean(0)
    full /= full[:count].square().mean().sqrt().clamp_min(1e-9)
    targets['dinov3_7b_all_patches'] = scores_for(full,panel,views,comparisons)
    atomic_json(destination/'result.json',{'fit':len(panel.train),'reviewed':len(accepted),
        'candidate_count':len(original['review']),'scores':targets,'seconds':time.monotonic()-started})
    atomic_json(destination/'state.json',{'stage':'completed'})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

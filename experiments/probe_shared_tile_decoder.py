"""Fit a spatially shared exact-target decoder over discrete locations and role endpoints."""
from collections import defaultdict
from hashlib import sha256
import json
from math import exp,sqrt
import time

import torch

from experiments.calibrate_relational_target import OUTPUT,SEED,SOURCE
from experiments.probe_concordant_natural_roles import DESTINATION as CONCORDANT
from experiments.probe_controlled_scoped_role_readout import graph_view
from experiments.probe_psg_spatial_factors import residual_gram
from experiments.probe_scoped_role_readout import normalized_targets
from experiments.prepare_relational_compositions import DESTINATION as CONTROLLED
from experiments.prepare_scoped_role_readout import LOCATION,REGIONS,ROLES
from graphbind.graph_canonical import canonical_graph
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'shared_tile_decoder'
VIEW_NAMES = ('inventory','location','unbound','bound')
TILES = 9
DIMS = (64,64,48)
ALPHAS = (.03,.1,.3,1.,3.,10.,30.)


def tiles_near(region: int):
    return [exp(-.7*((region//3-t//3)**2+(region%3-t%3)**2)) for t in range(TILES)]


def graph_design(graph: SceneGraph, view: str) -> torch.Tensor:
    """One vector per fixed output tile, observing only symbolic graph fields."""
    graph = canonical_graph(graph.symbols_only())
    nodes = {n.id:n for n in graph.nodes}
    physical = {key:n for key,n in nodes.items() if n.label not in REGIONS}
    anchors = {e.source:REGIONS.index(nodes[e.target].label) for e in graph.edges if e.predicate==LOCATION}
    features = [defaultdict(float) for _ in range(TILES)]
    node_scale = 1/sqrt(max(len(physical),1))
    loc_scale = 1/sqrt(max(len(anchors),1))
    roles = [e for e in graph.edges if e.predicate in ROLES]
    role_scale = 1/sqrt(max(len(roles),1))
    for tile in range(TILES):
        cells = features[tile]
        for node in physical.values():
            cells[0,'inventory',node.label] += node_scale
            for attr in node.attributes:
                cells[0,'attr',node.label,attr] += node_scale
        if view=='inventory':
            continue
        for identity,region in anchors.items():
            node = physical[identity]
            weight = tiles_near(region)[tile]*loc_scale
            cells[1,'local',node.label] += weight
            for attr in node.attributes:
                cells[1,'local_attr',node.label,attr] += weight
        if view=='location':
            continue
        for edge in roles:
            actor,item = (physical[key] for key in (edge.source,edge.target))
            actor_region,item_region = (anchors.get(key) for key in (edge.source,edge.target))
            item_weight = tiles_near(item_region)[tile] if item_region is not None else 1/TILES
            cells[2,'item_role',actor.label,edge.predicate,item.label] += item_weight*role_scale
            if view=='bound' and actor_region is not None:
                actor_weight = tiles_near(actor_region)[tile]*role_scale
                cells[2,'actor_role',actor.label,edge.predicate,item.label] += actor_weight
                relative = (None if item_region is None else
                            (item_region//3-actor_region//3,item_region%3-actor_region%3))
                cells[2,'offset',actor.label,edge.predicate,item.label,relative] += actor_weight
                for attr in actor.attributes:
                    cells[2,'actor_attr',actor.label,attr,edge.predicate,item.label] += actor_weight
    result = torch.zeros(TILES,sum(DIMS))
    for tile,counts in enumerate(features):
        for key,value in sorted(counts.items(),key=lambda pair:repr(pair[0])):
            part = key[0]
            number = int.from_bytes(sha256(repr(key).encode()).digest()[:4],'big')
            bucket = sum(DIMS[:part])+(number//2)%DIMS[part]
            result[tile,bucket] += value if number%2==0 else -value
    return result


def native_tiles(target: torch.Tensor,contract: NativeFeatureContract) -> torch.Tensor:
    count = len(target)
    levels,channels = len(contract.levels),contract.channels
    return (target.reshape(count,levels,3,4,3,4,channels)
            .permute(0,2,4,1,3,5,6).contiguous().reshape(count,TILES,-1))


def fold_stats(x,y):
    return {'gram':x.double().T@x.double(),'cross':x.T@y,
            'mean_energy':y.square().mean(dim=1).double().sum()}


def validate_fit(train,held):
    spectrum,basis = torch.linalg.eigh(train['gram'])
    penalty_scale = train['gram'].diagonal().mean().clamp_min(1e-9)
    cross = basis.float().T@train['cross']
    held_cross = basis.float().T@held['cross']
    interaction = residual_gram(cross)
    marginal = (cross*held_cross).double().mean(1)
    gram = basis.T@held['gram']@basis
    costs = {}
    for alpha in ALPHAS:
        inverse = (spectrum.clamp_min(0)+alpha*penalty_scale).reciprocal()
        cost = held['mean_energy'] - 2*(inverse*marginal).sum()
        cost += (gram*interaction*inverse[:,None]*inverse).sum()
        costs[alpha] = cost.item()
    return costs


def fit(x,y,families):
    groups = torch.tensor([int.from_bytes(sha256(f.encode()).digest()[:4],'big')%4 for f in families])
    moments = [fold_stats(x[groups==i].flatten(0,1),y[groups==i].flatten(0,1)) for i in range(4)]
    totals = {key:sum(item[key] for item in moments) for key in moments[0]}
    cv = defaultdict(float)
    for fold in moments:
        fitted = {key:totals[key]-fold[key] for key in totals}
        for alpha,value in validate_fit(fitted,fold).items():
            cv[alpha] += value/len(y)/TILES
    alpha = min(cv,key=cv.get)
    gram = totals['gram']
    penalty = alpha*gram.diagonal().mean().clamp_min(1e-9)
    chol = torch.linalg.cholesky(gram+penalty*torch.eye(len(gram),dtype=gram.dtype)).float()
    model = torch.cholesky_solve(totals['cross'],chol)
    return model,alpha,dict(cv)


def evaluate(rows, train_count, transfer_count, graphs, foils, foil_positions, feature_cache):
    contract = NativeFeatureContract()
    outputs,spec = normalized_targets(rows,train_count,feature_cache)
    target = native_tiles(outputs.pop('all_native_levels'),contract)
    train,held = target[:train_count],target[train_count:]
    baseline = held.square().mean((1,2)).tolist()
    errors = {}
    fits = {}
    for view in VIEW_NAMES:
        correct = torch.stack([graph_design(g,view) for g in graphs])
        false = torch.stack([graph_design(g,view) for g in foils])
        if view!='bound' and not torch.equal(correct[train_count:][foil_positions],false):
            raise ValueError('An actor swap changed an actor-blind readout input')
        model,alpha,cv = fit(correct[:train_count],train,[r['source_group'] for r in rows[:train_count]])
        main_error = ((correct[train_count:]@model)-held).square().mean((1,2)).tolist()
        false_error = ((false@model)-held[foil_positions]).square().mean((1,2)).tolist()
        fits[view] = {'alpha':alpha,'train_tile_cv_mse':cv}
        errors[view] = (main_error,false_error)
    records = []
    for i,row in enumerate(rows[train_count:train_count+transfer_count]):
        values = {view:errors[view][0][i] for view in VIEW_NAMES}
        records.append({'id':row['id'],'family':row['source_group'],'baseline':baseline[i],
                        'by_view':values,'bound_gain':values['unbound']-values['bound'],
                        'relation_gain':values['location']-values['bound'],
                        'location_gain':values['inventory']-values['location']})
    role = []
    for j,i in enumerate(foil_positions):
        row = rows[train_count+i]
        delta = errors['bound'][1][j]-errors['bound'][0][i]
        role.append({'id':row['id'],'family':row['source_group'],'margin':delta,'total':1,
                     'correct':.5 if abs(delta)<1e-10 else float(delta>0)})
    total_energy = sum(r['baseline'] for r in records)
    return {'fve':{view:1-sum(r['by_view'][view] for r in records)/total_energy for view in VIEW_NAMES},
            'fits':fits,'contrasts':{key:family_interval(records,key,'baseline',SEED,10000)
                                   for key in ('relation_gain','bound_gain','location_gain')},
            'role_accuracy':family_interval(role,'correct','total',SEED,10000),
            'records':records,'role_records':role,'native_target':spec}


def natural():
    input_data = json.loads((CONCORDANT/'protocol.json').read_text())['splits']
    accepted = json.loads((CONCORDANT/'visual_decisions.json').read_text())['reviews']
    candidates = {f['id']:f for f in json.loads((CONCORDANT/'review_candidates.json').read_text())}
    train,transfer,review = (input_data[key] for key in ('train','transfer','review'))
    review = [row for row in review if accepted[row['id']]['decision']=='accepted']
    rows = train+transfer+review
    return evaluate(rows,len(train),len(transfer),[SceneGraph.model_validate(r['agreed_graph']) for r in rows],
                    [SceneGraph.model_validate(candidates[r['id']]['agreed_wrong_graph']) for r in review],
                    list(range(len(transfer),len(transfer)+len(review))),SOURCE)


def controlled():
    input_data = json.loads((CONTROLLED/'manifest.json').read_text())['splits']
    train,transfer = (input_data[key] for key in ('train','unseen_codes'))
    rows = train+transfer
    graphs = [graph_view(row) for row in rows]
    paired = {(row['source_group'],row['variant']):graphs[len(train)+i] for i,row in enumerate(transfer)}
    foils = [paired[row['source_group'],1-row['variant']] for row in transfer]
    return evaluate(rows,len(train),len(transfer),graphs,foils,list(range(len(transfer))),CONTROLLED)


def run():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    result = {'natural':natural()}
    atomic_json(DESTINATION/'natural_result.json',result['natural'])
    result['controlled'] = controlled()
    result['seconds'] = time.monotonic()-started
    result['scope'] = ('Shared ridge map across the nine categorical scene regions. Sees human-readable graph '
                       'labels and role directions. Both the target and reconstructed output keep every native feature '
                       'level and cell. Uses registered transfer cohorts from previous readout tests.')
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(10)
    result = run()
    print(json.dumps({case:{k:r[k] for k in ('fve','contrasts','role_accuracy')}
                      for case,r in result.items() if case in ('natural','controlled')},indent=2))

"""Compare reconstruction of one fixed visual activation and the full spatial tensor."""
from collections import Counter
from hashlib import sha256
import json
import math
import time

import torch

from experiments.calibrate_relational_target import SEED, SOURCE
from experiments.prepare_scoped_role_readout import DESTINATION, GRID, LOCATION, REGIONS, ROLES, SITE
from experiments.probe_psg_spatial_factors import errors, graph_kernel, residual_gram, weights
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

ALPHAS = (.03, .1, .3, 1., 3., 10., 30., 100.)
SCOPES = ('inventory', 'location', 'interaction')


def descriptors(graph: SceneGraph, scope: str) -> dict:
    """Use only graph symbols. Location and interaction arms have the same inventory."""
    graph = graph.symbols_only()
    nodes = {n.id:n for n in graph.nodes}
    physical = {key:(n.label,tuple(n.attributes)) for key,n in nodes.items() if n.label not in REGIONS}
    positions = {key:'' for key in physical}
    for edge in graph.edges:
        if edge.predicate == LOCATION:
            if edge.source not in physical or nodes[edge.target].label not in REGIONS or positions[edge.source]:
                raise ValueError('Expected a single region anchor for each located physical node')
            positions[edge.source] = nodes[edge.target].label
    label = {key:props[0] for key,props in physical.items()}
    anchored = {key:(label[key],region) for key,region in positions.items()}
    blocks = {'category':Counter(label.values()), 'attributed':Counter(physical.values())}
    if scope != 'inventory':
        blocks |= {'location':Counter(region for region in positions.values() if region),
                   'categorized_location':Counter(term for term in anchored.values() if term[1]),
                   'attributed_location':Counter((physical[key],region) for key,region in positions.items() if region)}
    if scope == 'interaction':
        roles = [e for e in graph.edges if e.predicate in ROLES]
        blocks |= {
            'role':Counter((label[e.source],e.predicate,label[e.target]) for e in roles),
            'anchored_role':Counter((anchored[e.source],e.predicate,anchored[e.target]) for e in roles),
            'anchored_subject':Counter((anchored[e.source],e.predicate,label[e.target]) for e in roles),
            'attributed_role':Counter((physical[e.source],e.predicate,physical[e.target]) for e in roles),
        }
    if scope == 'unbound_interaction':
        roles = [e for e in graph.edges if e.predicate in ROLES]
        blocks |= {
            'role':Counter((label[e.source],e.predicate,label[e.target]) for e in roles),
            'categorized_item_location':Counter((label[e.source],e.predicate,anchored[e.target]) for e in roles),
            'item_role':Counter((e.predicate,label[e.target]) for e in roles),
            'attributed_item_role':Counter((label[e.source],e.predicate,physical[e.target]) for e in roles),
        }
    result = {('count', 'physical_nodes'):math.log1p(len(physical))/4}
    for name,counts in blocks.items():
        norm = math.sqrt(sum(count**2 for count in counts.values())) or 1.
        result.update({(name,term):count/norm for term,count in counts.items()})
    return result


def normalized_targets(rows: list[dict], fit_count: int, feature_source=SOURCE, *, read_features=feature_for) -> tuple[dict, dict]:
    contract = NativeFeatureContract()
    full = torch.empty((len(rows),len(contract.levels),contract.tokens,contract.channels))
    squares = torch.zeros(len(contract.levels),1,1,dtype=torch.float64)
    for i,row in enumerate(rows):
        full[i].copy_(read_features(row,feature_source,contract).levels)
        if i < fit_count:
            squares += full[i].square().mean((1,2),keepdim=True).double()
    center = full[:fit_count].mean(0)
    variance = (squares/fit_count-center.square().mean((1,2),keepdim=True)).float()
    site = SITE[0]*GRID+SITE[1]
    final = contract.levels.index('final')
    local = full[:,final,site].contiguous()
    local_mean = center[final,site]
    local_variance = (local[:fit_count]-local_mean).square().mean()
    if (variance<=0).any() or local_variance<=0:
        raise ValueError('Training activations do not have positive variance in every target')
    full.sub_(center).div_(variance.sqrt())
    local.sub_(local_mean).div_(local_variance.sqrt())
    return {'single_native_cell':local, 'all_native_levels':full.flatten(1)}, {
        'native_contract':contract.fingerprint(), 'site_0based':SITE, 'layer':'final',
        'local_train_variance':local_variance.item(), 'full_train_variances':variance.flatten().tolist(),
    }


def direct_errors(coefficients, values, fit, held):
    accum = torch.zeros(len(held),dtype=torch.float64)
    for chunk in values.split(16384,dim=1):
        prediction = coefficients @ chunk[fit].double()
        accum += (prediction-chunk[held].double()).square().sum(1)
    return accum/values.shape[1]


def measure(target_values, rows, fit_count, transfer_count, kernels, foils, role_positions) -> dict:
    target = residual_gram(target_values)
    folds = torch.tensor([int.from_bytes(sha256(r['source_group'].encode()).digest()[:4],'big')%4
                          for r in rows[:fit_count]])
    fold_pairs = [((folds!=i).nonzero().flatten(),(folds==i).nonzero().flatten()) for i in range(4)]
    fit, held = torch.arange(fit_count), torch.arange(fit_count,len(rows))
    true_role_indices = held[role_positions]
    foil_indices = torch.arange(len(rows),len(rows)+len(foils))
    baseline = target.diag()[held]
    output = {}
    for scope,graph in kernels.items():
        cv = {alpha:sum(errors(weights(graph,tr,dev,alpha),target,tr,dev).sum().item()
                        for tr,dev in fold_pairs) for alpha in ALPHAS}
        best = min(cv,key=cv.get)
        coefficients = weights(graph,fit,held,best)
        swapped = weights(graph,fit,foil_indices,best)
        measured = direct_errors(coefficients,target_values,fit,held)
        measured_foil = direct_errors(swapped,target_values,fit,true_role_indices)
        discrepancy = max((measured-errors(coefficients,target,fit,held)).abs().max().item(),
                          (measured_foil-errors(swapped,target,fit,true_role_indices)).abs().max().item())
        if discrepancy>1e-8:
            raise ValueError(f'{scope} Gram and direct errors differ by {discrepancy:.8g}')
        output[scope] = {'alpha':best,'train_family_cv':cv,'error':measured,'foil_error':measured_foil,
                         'max_mse_discrepancy':discrepancy}
    aggregate = {}
    records = [dict(family=r['source_group'], id=r['id'], baseline=baseline[i].item(),
                    **{f'{s}_error':output[s]['error'][i].item() for s in kernels})
               for i,r in enumerate(rows[fit_count:fit_count+transfer_count])]
    denominator = sum(r['baseline'] for r in records)
    for scope in kernels:
        records_delta = [r | {'gain_inventory':r['inventory_error']-r[f'{scope}_error'],
                              'gain_location':r['location_error']-r[f'{scope}_error']} for r in records]
        role_records = []
        for i,(position,foil) in enumerate(zip(role_positions,foils)):
            row = rows[fit_count+position]
            true_error, wrong_error = output[scope]['error'][position].item(),output[scope]['foil_error'][i].item()
            margin = wrong_error-true_error
            role_records.append({'family':row['source_group'],'id':row['id'],'predicate':foil['predicate'],
                                 'true_error':true_error,'foil_error':wrong_error,'margin':margin,'total':1,
                                 'correct':.5 if abs(margin)<=1e-10 else float(margin>0)})
        aggregate[scope] = {key:value for key,value in output[scope].items() if not key.endswith('error')}
        aggregate[scope] |= {
            'fve':1-sum(r[f'{scope}_error'] for r in records)/denominator,
            'vs_inventory':family_interval(records_delta,'gain_inventory','baseline',SEED,10000),
            'vs_location':family_interval(records_delta,'gain_location','baseline',SEED,10000),
            'role_accuracy':family_interval(role_records,'correct','total',SEED,10000),
            'role_mse_margin':family_interval(role_records,'margin','total',SEED,10000),
            'role_records':role_records,
        }
    return {'scopes':aggregate,'transfer_records':records}


def run(destination=DESTINATION, compare_unbound=False) -> dict:
    path = destination/('binding_control_result.json' if compare_unbound else 'result.json')
    if path.exists():
        raise FileExistsError(f'Retain the completed diagnostic at {path}')
    started = time.monotonic()
    protocol = json.loads((destination/'protocol.json').read_text())
    visual = json.loads((destination/'visual_decisions.json').read_text())['reviews']
    all_foils = json.loads((destination/'review_candidates.json').read_text())
    if {f['id'] for f in all_foils} != set(visual):
        raise ValueError('Each proposed foil requires a recorded visual review decision')
    accepted = {key for key,v in visual.items() if v['decision']=='accepted'}
    train, transfer, candidates = (protocol['splits'][split] for split in ('train','transfer','review'))
    role_rows = [r for r in candidates if r['id'] in accepted]
    if not role_rows:
        raise ValueError('The role diagnostic requires at least one visually distinguishable foil')
    rows = train+transfer+role_rows
    foils_by_id = {f['id']:f for f in all_foils}
    foils = [foils_by_id[r['id']] for r in role_rows]
    graph = [SceneGraph.model_validate(r['graph']) for r in rows]
    wrong = [SceneGraph.model_validate(f['wrong_graph']) for f in foils]
    for property_of in (lambda r:r['source_group'],lambda r:r['provenance']['image_sha256']):
        if len({property_of(r) for r in rows})!=len(rows):
            raise ValueError('Role experiment repeats a family or a byte-identical input')
    for g,foil in zip(graph[-len(foils):],wrong):
        if (canonical_graph_json(g)==canonical_graph_json(foil)
                or descriptors(g,'location')!=descriptors(foil,'location')):
            raise ValueError('Reviewed foil must change only a graph binding and preserve the location descriptors')
        if compare_unbound and descriptors(g,'unbound_interaction')!=descriptors(foil,'unbound_interaction'):
            raise ValueError('A reviewed foil changes the unbound category, predicate or item description')
    scopes = (*SCOPES,'unbound_interaction') if compare_unbound else SCOPES
    kernels = scoped_kernels(graph, wrong, len(train),scopes=scopes)
    state = destination/('binding_control_state.json' if compare_unbound else 'state.json')
    atomic_json(state,{'stage':'loading_frozen_targets','rows':len(rows)})
    target_data, target_contract = normalized_targets(rows,len(train))
    results = {}
    for scope,values in target_data.items():
        atomic_json(state,{'stage':'fitting','target':scope})
        results[scope] = measure(values,rows,len(train),len(transfer),kernels,foils,
                                 list(range(len(transfer),len(transfer)+len(foils))))
        interaction = results[scope]['scopes']['interaction']
        results[scope]['diagnostic_pass'] = all((interaction['fve']>0,
            interaction['vs_location']['estimate']>=protocol['minimum_useful_fve_gain'],
            interaction['vs_location']['ci95'][0]>0,interaction['role_accuracy']['ci95'][0]>.5))
        if compare_unbound:
            gains = [row | {'gain':row['unbound_interaction_error']-row['interaction_error']}
                     for row in results[scope]['transfer_records']]
            results[scope]['bound_minus_unbound'] = family_interval(gains,'gain','baseline',SEED,10000)
    details = {'targets':results,'contract':target_contract,'train_families':len(train),
               'transfer_families':len(transfer),'reviewed_foil_families':len(foils),
               'seconds':time.monotonic()-started,
               'scope':'Supplied scoped natural graph probe. Ridge selects regularization on fitting families. '
                       'The scope is annotation-assisted. The role diagnostic is separate from the transfer panel. '
                       'The local descriptors are not a claim about arbitrary graph topology or free-running parsers.'}
    atomic_json(path,details)
    atomic_json(state,{'stage':'completed'})
    return details


def scoped_kernels(graphs: list[SceneGraph], foils: list[SceneGraph], fit_count: int, scopes=SCOPES) -> dict:
    return {view:graph_kernel([descriptors(g,view) for g in graphs[:fit_count]],
                              [descriptors(g,view) for g in graphs[fit_count:]+foils]) for view in scopes}


if __name__ == '__main__':
    torch.set_num_threads(5)
    result = run()
    print(json.dumps({target:{scope:{key:view[key] for key in ('fve','vs_inventory','vs_location','role_accuracy')}
                              for scope,view in comparison['scopes'].items()}
                      for target,comparison in result['targets'].items()},indent=2))

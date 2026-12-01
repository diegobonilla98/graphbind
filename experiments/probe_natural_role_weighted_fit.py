"""Test whether graph-local fitting improves whole-tensor natural interaction reconstruction."""
import json
from pathlib import Path

import numpy as np
import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_scoped_role_readout import ROLES
from experiments.probe_cell_role_decoder import CONTRACT, Panel, cell_centers, load_panels, spatial_kernel, study
from experiments.probe_cell_role_resolution import DESTINATION as GQA_FIT, refine, registered_records
from experiments.probe_cell_role_source import DESTINATION as PSG_FIT, select
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'natural_role_weighted_fit'
SUPPORT_STRENGTH = 8.


def weights_for(record: dict) -> np.ndarray:
    graph = SceneGraph.model_validate(record).symbols_only()
    nodes,positions = cell_centers(graph)
    support = np.zeros(CONTRACT.tokens,dtype=np.float32)
    for relation in graph.edges:
        if relation.predicate not in ROLES:
            continue
        actor_kind = nodes[relation.source].label
        item = positions.get(relation.target)
        centers = [positions[key] for key,node in nodes.items() if node.label==actor_kind and key in positions]
        if item is not None:
            centers.extend(tuple((a+b)/2 for a,b in zip(item,center)) for center in tuple(centers))
            centers.append(item)
        for center in centers:
            np.maximum(support,spatial_kernel(center,1.65),out=support)
    masses = 1+SUPPORT_STRENGTH*support
    return masses/masses.mean()


def verify_blind_support(held: list[Panel]) -> dict:
    differences = {}
    for panel in held:
        actual = {row['id']:g for row,g in zip(panel.rows,panel.graphs,strict=True)}
        largest = max(float(abs(weights_for(actual[key])-weights_for(g)).max()) for key,g in panel.foils.items())
        if largest>1e-6:
            raise ValueError('A reviewed actor reassignment changes the location weighting relative to the blind control')
        differences[panel.name] = largest
    return differences


def comparison(before: dict, after: dict, held: Panel) -> dict:
    scored = []
    for a,b in zip(before['records'],after['records'],strict=True):
        if (a['id']!=b['id'] or a['family']!=b['family'] or a['baseline']!=b['baseline']
                or abs(a['errors']['base']-b['errors']['base'])>1e-8):
            raise ValueError('Role-local fitting changed a held image, target or frozen common decoder')
        if a['id'] not in held.foils:
            scored.append({'family':a['family'],'baseline':a['baseline'],
                           'weighted_minus_unweighted_bound':a['errors']['bound']-b['errors']['bound'],
                           'weighted_minus_unweighted_blind':a['errors']['blind']-b['errors']['blind']})
    return {name:family_interval(scored,name,'baseline',SEED,10000)
            for name in ('weighted_minus_unweighted_bound','weighted_minus_unweighted_blind')}


def run() -> dict:
    DESTINATION.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    (gqa,held),_ = load_panels()
    registry = json.loads((SOURCE/'selection.json').read_text())['splits']['train']
    psg = select(len(gqa.rows),gqa,held,registry)
    raw = registered_records([gqa,psg,*held])
    held = [refine(panel,raw) for panel in held]
    protocol = {'scope':'For both equal-capacity role heads, reweight the TRAIN residual fit near the named item, '
                        'all same-class candidate actors and their midpoints. Unit mean per image, positive weights '
                        'everywhere. The base fit, raw targets, native level normalization, regularization selection, '
                        'amplitude calibration and held scoring remain the same unweighted whole-tensor objective.',
                'support_strength':SUPPORT_STRENGTH,'max_support_changes_under_foil':verify_blind_support(held)}
    atomic_json(DESTINATION/'protocol.json',protocol)
    results = {}
    for key,training,comparator in [('gqa',gqa,GQA_FIT),('psg',psg,PSG_FIT)]:
        panel = refine(training,raw)
        local = torch.from_numpy(np.stack([weights_for(g) for g in panel.graphs]))
        scored = study(panel,held,DESTINATION,role_cell_weights=local)
        name = f'{panel.name}_split.json'
        if json.loads((DESTINATION/name).read_text())!=json.loads((comparator/name).read_text()):
            raise ValueError('The location weighting experiment changed the original fitting or scoring families')
        before = json.loads((comparator/'result.json').read_text())['panels']
        scored['vs_unweighted'] = {p.name:comparison(before[p.name],scored['panels'][p.name],p) for p in held}
        scored['fitting_cell_weight_range'] = [float(local.min()),float(local.max())]
        results[key] = scored
        atomic_json(DESTINATION/f'{key}_result.json',scored)
    atomic_json(DESTINATION/'result.json',results)
    return results


if __name__=='__main__':
    torch.set_num_threads(8)
    x = run()
    print(json.dumps({key:{panel:{'fve':row['fve'],'role_accuracy':row['role_accuracy'],'contrasts':row['contrasts']}
                           for panel,row in value['panels'].items()} for key,value in x.items()},indent=2))

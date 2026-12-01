"""Add cross-fitted graph role residuals to the same frozen location readout."""
import json
import time

import torch

from experiments.calibrate_relational_target import SEED
from experiments.probe_contextual_role_target import DESTINATION, TARGETS, graph_inputs, panels
from experiments.probe_scoped_role_readout import scoped_kernels
from experiments.probe_scoped_role_residual import compare
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval

BRANCHES = ('location','unbound_interaction','interaction')


def run():
    path = DESTINATION/'crossfit_residual_result.json'
    if path.exists():
        raise FileExistsError(f'Retain the completed comparison at {path}')
    state = DESTINATION/'crossfit_state.json'
    result = {}
    started = time.monotonic()
    for panel in panels():
        stored = torch.load(DESTINATION/f'{panel.name}_vectors.pt',weights_only=True,map_location='cpu')
        rows = panel.rows
        if stored['ids'] != [r['id'] for r in rows]:
            raise ValueError('Frozen targets and the locked graph panel differ')
        n = len(panel.train)
        graphs,foils = graph_inputs(panel)
        kernels = scoped_kernels(graphs,foils,n,scopes=BRANCHES)
        scores = {}
        for name,raw in zip(TARGETS,stored['targets'].unbind(1),strict=True):
            atomic_json(state,{'stage':'fitting','panel':panel.name,'target':name})
            residual = raw-raw[:n].mean(0)
            values = residual/residual[:n].square().mean().sqrt().clamp_min(1e-9)
            score = compare(values,rows,[{'predicate':p} for p in panel.predicates],kernels,n,len(panel.transfer),
                            branches=BRANCHES,role_positions=panel.role_positions)
            contrasts = [r | {'gain':r['unbound_interaction_error']-r['interaction_error']} for r in score['records']]
            score['bound_minus_unbound'] = family_interval(contrasts,'gain','baseline',SEED,10000)
            scores[name] = score
        result[panel.name] = scores
        atomic_json(DESTINATION/f'{panel.name}_crossfit_residual.json',scores)
    output = {'panels':result,'seconds':time.monotonic()-started,
              'scope':'All arms reuse the exact frozen location base. The three residuals train on identical out-of-fold '
                      'errors and share the same TRAIN-family penalty and amplitude selection grid including zero. '
                      'All panels and frozen vectors are unchanged from the direct decoder comparison.'}
    atomic_json(path,output)
    atomic_json(state,{'stage':'completed'})
    return output


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({panel:{target:{'residual_amplitude':m['scopes']['interaction']['residual_amplitude'],
        'vs_frozen_location':m['scopes']['interaction']['vs_frozen_location'],
        'vs_unbound':m['bound_minus_unbound'],'role_accuracy':m['scopes']['interaction']['role_accuracy']}
        for target,m in targets.items()} for panel,targets in result['panels'].items()},indent=2))

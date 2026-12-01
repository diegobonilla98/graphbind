"""Fit role effects on top of the same frozen actor-marginalized prediction."""
import json

import torch

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.probe_cell_role_decoder import load_panels, study
from experiments.probe_cell_role_resolution import DESTINATION as GQA_FIT, refine, registered_records
from experiments.probe_cell_role_source import DESTINATION as PSG_FIT, select
from experiments.probe_natural_role_weighted_fit import comparison
from graphbind.image_data import atomic_json

DESTINATION = OUTPUT/'natural_binding_residual'


def run():
    DESTINATION.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    (gqa,held),_ = load_panels()
    eligible = json.loads((SOURCE/'selection.json').read_text())['splits']['train']
    psg = select(len(gqa.rows),gqa,held,eligible)
    raw = registered_records([gqa,psg,*held])
    held = [refine(panel,raw) for panel in held]
    atomic_json(DESTINATION/'protocol.json',{'scope':'Freeze the matched source actor-blind predictor. Train a '
        '64-feature additional branch against its whole-tensor residual using the exact bound feature field '
        'minus the same-label marginalized field. A relation with only one possible actor contributes zero '
        'contrast; averaging over actors removes the extra term. Identical fitting and held families, named '
        'locations, target statistics and unweighted full-native loss. Calibration selects ridge and scale from '
        'TRAIN only. Report both full-tensor gain and correct versus wrong endpoint rankings.'})
    results = {}
    for key,training,comparator in [('gqa',gqa,GQA_FIT),('psg',psg,PSG_FIT)]:
        panel = refine(training,raw)
        learned = study(panel,held,DESTINATION,conditional_roles=True)
        part = f'{panel.name}_split.json'
        old = json.loads((comparator/part).read_text())
        new = json.loads((DESTINATION/part).read_text())
        if old!=new:
            raise ValueError('The new correction changed the original data separation')
        original = json.loads((comparator/'result.json').read_text())['panels']
        learned['vs_independent_role_head'] = {}
        for p in held:
            before,after = original[p.name],learned['panels'][p.name]
            shared_delta = max(abs(r['errors']['blind']-q['errors']['blind'])
                               for r,q in zip(before['records'],after['records'],strict=True))
            if shared_delta>2e-7:
                raise ValueError(f'The matched blind predictor changed by {shared_delta}')
            gains = comparison(before,after,p)
            learned['vs_independent_role_head'][p.name] = {
                'fve_gain':gains['weighted_minus_unweighted_bound'],'max_blind_error_change':shared_delta}
        results[key] = learned
        atomic_json(DESTINATION/f'{key}_result.json',learned)
    atomic_json(DESTINATION/'result.json',results)
    return results


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({k:{name:{'fve':p['fve'],'bound_minus_blind':p['contrasts']['bound_minus_blind'],
                              'role_accuracy':p['role_accuracy']} for name,p in arm['panels'].items()}
                      for k,arm in result.items()},indent=2))

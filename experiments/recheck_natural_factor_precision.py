"""Recompute preserved natural ridge panels using float64 native-target Gram arithmetic."""
import json

import torch

from experiments.calibrate_relational_target import OUTPUT
from experiments.probe_psg_spatial_factors import compare, run as raw_psg
from experiments.run_psg_readiness_residual import prepare_training_view
from graphbind.image_data import atomic_json


def run() -> dict:
    reports = {}
    inputs = {name:json.loads((OUTPUT/f'{name}_readiness_cohort'/'manifest.json').read_text()) for name in ('psg','gqa')}
    reviews = json.loads((OUTPUT/'reviewed_natural_roles'/'decisions.json').read_text())['reviews']
    reports['original_psg_panel'] = raw_psg()
    flagged = json.loads((OUTPUT/'psg_role_quality.json').read_text())['cohorts']['pilot_training']['flagged_edges']
    angular = json.loads((OUTPUT/'psg_readiness_cohort'/'qualitative_order_sparse_view.json').read_text())
    for name,cohort in inputs.items():
        reviewed = {key:row for key,row in reviews[name].items() if row['decision']=='accepted'}
        train = prepare_training_view(cohort['train'],flagged) if name=='psg' else cohort['train']
        augmented = (prepare_training_view(angular['train'],flagged), angular['development']) if name=='psg' else None
        reports[f'expanded_{name}_panel'] = compare(train,cohort['development'],reviewed,augmented)
    result = dict(status='completed',panels=reports,scope='Same registered inputs, model design, train-only tuning and evaluations. '
                  'Native target Gram dot products accumulate in float64. Earlier files are retained.')
    atomic_json(OUTPUT/'natural_factor_precision_recheck.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    for panel,report in run()['panels'].items():
        print(panel)
        for name,model in report['views'].items():
            pairs = model['role_swaps']
            print(name,model['fve'],model['vs_bag'],sum(r['correct_lower_error'] for r in pairs),len(pairs))

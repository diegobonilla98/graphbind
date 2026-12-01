"""Evaluate two frozen source-specific role fits under one loss per held panel."""
import json

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED
from experiments.probe_cell_role_decoder import CONTRACT, load_panels, measure
from experiments.probe_cell_role_resolution import DESTINATION as GQA_FIT, refine, registered_records
from experiments.probe_cell_role_source import DESTINATION as PSG_FIT
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval

DESTINATION = OUTPUT/'cell_role_common_scoring'
WEIGHTS = {'gqa':GQA_FIT/'natural_train_weights.pt','psg':PSG_FIT/'psg_train_weights.pt'}
REFERENCES = {'gqa':'gqa','corroborated_transfer':'psg'}
ORIGINAL_RESULTS = {'gqa':GQA_FIT/'result.json','psg':PSG_FIT/'result.json'}


def native_bank(path):
    data = torch.load(path,map_location='cuda',weights_only=True)
    if data['native_contract']!=CONTRACT.fingerprint():
        raise ValueError(f'Native target contract mismatch in {path}')
    return data['norm'],data['base'],data['weights']


def run():
    DESTINATION.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    (_,held),_ = load_panels()
    raw = registered_records(held)
    banks = {key:native_bank(path) for key,path in WEIGHTS.items()}
    original = {key:json.loads(path.read_text())['panels'] for key,path in ORIGINAL_RESULTS.items()}
    panels = {}
    for item in held:
        panel = refine(item,raw)
        matched = REFERENCES[panel.name]
        transfer = next(source for source in banks if source!=matched)
        metrics = {source:measure(panel,*bank,score_norm=banks[matched][0]) for source,bank in banks.items()}
        for arm, fve in metrics[matched]['fve'].items():
            if abs(fve-original[matched][panel.name]['fve'][arm])>1e-6:
                raise ValueError(f'Rescoring changed the originally matched loss for {panel.name}, {arm}')
        paired = []
        for same,other in zip(metrics[matched]['role_records'],metrics[transfer]['role_records'],strict=True):
            if same['id']!=other['id'] or same['family']!=other['family']:
                raise ValueError('The two forecasts do not score identical reviewed cases')
            paired.append({'family':same['family'],'gain':same['correct']-other['correct'],'total':1})
        panels[panel.name] = {'common_scoring_reference':matched,'fits':metrics,
                              'matched_minus_transfer_role_accuracy':family_interval(paired,'gain','total',SEED,10000)}
    result = {'scope':'Invert each fit’s original training normalization. For each held panel, score both frozen '
                      'models against the corresponding source TRAIN mean and level weights. Preserve the native '
                      'full tensor, the graph and foil, and the individual models’ original training objectives.',
              'weight_files':{key:str(path) for key,path in WEIGHTS.items()},'panels':panels}
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({key:{'matched_advantage':panel['matched_minus_transfer_role_accuracy'],
                           'scores':{source:{'fve':m['fve'],'role_accuracy':m['role_accuracy']}
                                     for source,m in panel['fits'].items()}}
                      for key,panel in result['panels'].items()},indent=2))

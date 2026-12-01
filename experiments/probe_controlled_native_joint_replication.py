"""Repeat the free-graph comparison on a second optimizer seed and held render panel."""
from hashlib import sha256
import json

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED
from experiments import probe_controlled_native_held_panel as held
from experiments import probe_controlled_native_joint as joint
from graphbind.image_data import atomic_json

DESTINATION = OUTPUT/'controlled_native_joint_replication'
CONFIRMATION = OUTPUT/'controlled_batched_exploration'
SEED_OFFSET = 93817
UPDATE_COUNT = 10
WALL_SECONDS = 810


def run():
    DESTINATION.mkdir(exist_ok=False)
    seed = SEED+SEED_OFFSET
    archive = held.PREVIOUS/'protocol.json'
    warm = joint.NEUTRAL/'protocol.json'
    expanded = held.OUT/'protocol.json'
    excluded_training = json.loads(archive.read_text())['update_ids']+json.loads(warm.read_text())['training_ids']
    excluded_held = json.loads(expanded.read_text())['held_ids']
    splits = json.loads((held.CACHE/'manifest.json').read_text())['splits']
    old = json.loads((held.PREVIOUS/'result.json').read_text())
    locked = held.locked_panel(splits,old,other_held_ids=excluded_held,seed=seed)
    contract = {'seed':seed,'attempted_update_families':UPDATE_COUNT,'planned_draws_per_held_image':held.SAMPLES,
        'held_ids':[r['id'] for r in locked], 'prior_manifests':{str(p):sha256(p.read_bytes()).hexdigest()
                                                               for p in (archive,warm,expanded)},
        'gate':{'required_matched_updates':8,'min_paired_fve_gain':0.01,'min_sampled_joint_fve':0.0,
                'min_sampled_joint_completion':0.95,'max_allowed_holding_loss_fraction':0.02,
                'require_paired_fve_positive_lower_family_bound':True},
        'scope':'Same role-neutral starting policy and graph-only decoder basis, new update families and seed, '
                'exact same single-sample native policy replay for optimization. Train no graph-label loss. '
                'Both sampled parsers are also evaluated across both decoders without additional draws. '
                'The primary held panel excludes every earlier free-joint evaluation family. The four earlier '
                'held renders serve as secondary engineering checks. This is a controlled-render comparison.'}
    atomic_json(DESTINATION/'precommit.json',contract)
    fitted = joint.run(DESTINATION/'fit',CONFIRMATION,training_seed=seed,update_count=UPDATE_COUNT,
                       wall_seconds=WALL_SECONDS,excluded_training_ids=excluded_training)
    if fitted['status']!='completed':
        return fitted
    tested = held.run(DESTINATION/'held',DESTINATION/'fit',other_held_ids=excluded_held,seed=seed,crossed=True)
    evaluated = json.loads((DESTINATION/'held'/'protocol.json').read_text())
    if evaluated['held_ids']!=contract['held_ids']:
        raise ValueError('The larger free-graph evaluation departed from its pre-score lock')
    gain,test_joint = tested['contrasts']['fve_gain'],tested['scores']['joint']
    checks = {'matched_updates':fitted['matched_steps']>=8, 'paired_fve':gain['estimate']>=.01 and gain['ci95'][0]>0,
              'absolute_sampled_fve':test_joint['fve']>0.,'completion':test_joint['complete']/tested['draws_per_arm']>=.95,
              'holding':tested['contrasts']['holding_exact_gain']['estimate']>=-.02}
    result = {'passed':all(checks.values()),'criteria':checks,'matched_steps':fitted['matched_steps'],
              'scores':tested['scores'],'contrasts':tested['contrasts']}
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps(run(),indent=2))

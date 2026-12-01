"""Evaluate the locked contextual-role replication and the unchanged full spatial target."""
import json
from pathlib import Path
import time

import torch

from experiments.calibrate_relational_target import SEED, SOURCE
from experiments.prepare_contextual_role_replication import DESTINATION
from experiments.probe_contextual_role_residual import BRANCHES
from experiments.probe_contextual_role_target import DESTINATION as ORIGINAL
from experiments.probe_contextual_role_target import Panel, final_prefill, graph_inputs, panels
from experiments.probe_scoped_role_readout import scoped_kernels
from experiments.probe_scoped_role_residual import compare
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import SceneGraph


def locked_panel():
    protocol = json.loads((DESTINATION/'protocol.json').read_text())
    decisions = json.loads((DESTINATION/'visual_decisions.json').read_text())['reviews']
    checks = {r['id']:r for r in protocol['review_candidates']}
    if set(decisions)!=set(checks) or any(v['decision'] not in ('accepted','rejected') for v in decisions.values()):
        raise ValueError('Every planned review candidate requires an explicit visual decision')
    prior = list(panels())[-1]
    review = [r for r in protocol['review'] if decisions[r['id']]['decision']=='accepted']
    if not review or [r['id'] for r in prior.train]!=protocol['fit_ids']:
        raise ValueError('The replication needs reviewed foils and the original unmodified fitting cohort')
    panel = Panel('replication',SOURCE,DESTINATION/'protocol.json',prior.train,protocol['transfer'],review,
                  [SceneGraph.model_validate(checks[r['id']]['agreed_wrong_graph']) for r in review],
                  [checks[r['id']]['predicate'] for r in review])
    return panel,protocol


@torch.inference_mode()
def collect(panel, contract):
    first = torch.load(ORIGINAL/'corroborated_psg_vectors.pt',weights_only=True,map_location='cpu')
    count = len(panel.train)
    if first['ids'][:count]!=[r['id'] for r in panel.train]:
        raise ValueError('Frozen contextual fitting vectors differ from the locked fitting cohort')
    native = [feature_for(row,SOURCE,contract).levels for row in panel.train]
    contextual = list(first['targets'][:count,0])
    settings = json.loads(SETTINGS.read_text())
    controller = LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                              local_model_path=settings['local_model_path'])
    held = panel.transfer+panel.review
    for i,row in enumerate(held):
        record = extract_native_features(controller,Path(row['registered_pixels']),contract)
        if record.image_sha256!=row['provenance']['image_sha256']:
            raise ValueError(f'Restored photo changed before activation extraction for {row["id"]}')
        contextual.append(final_prefill(controller,record))
        native.append(record.levels)
        if i%8==0 or i+1==len(held):
            atomic_json(DESTINATION/'state.json',{'stage':'extracting','done':i+1,'total':len(held)})
    return torch.stack(contextual), torch.stack(native)


def evaluate(panel, protocol, contextual, native):
    count = len(panel.train)
    graphs,foils = graph_inputs(panel)
    kernels = scoped_kernels(graphs,foils,count,scopes=BRANCHES)
    contextual = contextual-contextual[:count].mean(0)
    contextual /= contextual[:count].square().mean().sqrt().clamp_min(1e-9)
    full = native.float()
    full -= full[:count].mean(0)
    full /= full[:count].square().mean((0,2,3),keepdim=True).sqrt().clamp_min(1e-9)
    truth = [{'predicate':p} for p in panel.predicates]
    scores = {}
    for name,values in (('contextual_prefill',contextual),('full_native_vision_tensor',full.flatten(1))):
        atomic_json(DESTINATION/'state.json',{'stage':'fitting','target':name})
        result = compare(values,panel.rows,truth,kernels,count,len(panel.transfer),branches=BRANCHES,
                         role_positions=panel.role_positions)
        rows = [r | {'gain':r['unbound_interaction_error']-r['interaction_error']} for r in result['records']]
        result['bound_minus_unbound'] = family_interval(rows,'gain','baseline',SEED,10000)
        roles = result['scopes']['interaction']
        limit = protocol['gates']
        result['readiness_pass'] = all((roles['fve']>0,
            roles['vs_frozen_location']['estimate']>=limit['fve_gain_over_location_at_least'],
            roles['vs_frozen_location']['ci95'][0]>0,result['bound_minus_unbound']['ci95'][0]>0,
            roles['role_accuracy']['estimate']>=limit['reviewed_accuracy_at_least'],
            roles['role_accuracy']['ci95'][0]>limit['reviewed_accuracy_lower_limit_above']))
        scores[name] = result
        atomic_json(DESTINATION/f'{name}_result.json',result)
    return scores


def run():
    path = DESTINATION/'result.json'
    if path.exists():
        raise FileExistsError(f'Retain the completed replication at {path}')
    panel,protocol = locked_panel()
    graph_inputs(panel)
    started = time.monotonic()
    contract = NativeFeatureContract()
    contextual,native = collect(panel,contract)
    torch.cuda.empty_cache()
    torch.save({'ids':[r['id'] for r in panel.rows],'contract':contract.fingerprint(),
                'contextual_prefill':contextual,'native_feature_levels':native},DESTINATION/'frozen_targets.pt')
    result = {'counts':{'fit':len(panel.train),'transfer':len(panel.transfer),'reviewed':len(panel.review)},
              'targets':evaluate(panel,protocol,contextual,native),'seconds':time.monotonic()-started,
              'scope':protocol['scope']}
    atomic_json(path,result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({name:{'gain':result['scopes']['interaction']['vs_frozen_location'],
        'role_accuracy':result['scopes']['interaction']['role_accuracy'],
        'vs_unbound':result['bound_minus_unbound'],'gate':result['readiness_pass']}
        for name,result in result['targets'].items()},indent=2))

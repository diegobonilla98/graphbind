"""Compare matched free-running object and indexed parsers on the cached PSG cohort."""
import json
import os
import random
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_natural_relational_readiness import DESTINATION as COHORT
from experiments.run_psg_readiness_residual import prepare_training_view
from experiments.train_relational_residual import SETTINGS, load_model, reviewed_reassignment
from graphbind.image_data import atomic_json
from graphbind.relational_autoencoder import save_reset_checkpoint
from graphbind.relational_evaluation import actual_predictions, family_interval, feature_for
from graphbind.relational_optimization import make_optimizer, warmstart_update
from graphbind.relational_training import memory_guard
from graphbind.schema import SceneGraph
from graphbind.symbolic_audit import symbolic_alignment

DESTINATION = OUTPUT/'natural_psg_parser_readiness'
ARM = 'spatial'
RANDOM_DEV = 16
TOKEN_BUDGET = 768
MAX_SECONDS_PER_ARM = 1080


def select_development(rows: list[dict], reviews: dict) -> tuple[list[dict], list[dict]]:
    random_panel = sorted(rows, key=lambda row: row['id'])
    random.Random(SEED).shuffle(random_panel)
    random_panel = random_panel[:RANDOM_DEV]
    reviewed = {key for key, review in reviews.items() if review['decision']=='accepted'}
    role_panel = [row for row in rows if row['id'] in reviewed]
    if len(random_panel) != RANDOM_DEV or {row['id'] for row in role_panel} != reviewed or not reviewed:
        raise ValueError('Natural parser panel is incomplete')
    return random_panel, role_panel


def role_evidence(prediction: SceneGraph, reference: SceneGraph, review: dict) -> dict:
    """Compare support for two vetted bindings without claiming a grounded correspondence."""
    original = symbolic_alignment(prediction,reference)
    alternative = symbolic_alignment(prediction,reviewed_reassignment(reference,review))
    a,b = (m['matched_positive_attribute_edge_score'] for m in (original,alternative))
    mapping = original['target_to_prediction']
    edge_supported = any(
        e.status == 'present' and e.predicate == review['predicate']
        and e.source == mapping.get(review['source']) and e.target == mapping.get(review['target'])
        for e in prediction.edges
    )
    exact = original['alignment_exact'] and alternative['alignment_exact']
    if not exact:
        outcome = 'approximate_alignment'
    elif a > b and edge_supported:
        outcome = 'original_supported'
    elif b > a:
        outcome = 'foil_preferred'
    else:
        outcome = 'unresolved'
    return {'outcome':outcome,'original_positive_score':a,'foil_positive_score':b,
            'tested_edge_supported':edge_supported,'exact_alignments':exact}


def summarize(audits: dict[str, dict], random_panel: list[dict], role_panel: list[dict], reviews: dict) -> dict:
    records = []
    for row in random_panel:
        audit = audits[row['id']]
        reference = SceneGraph.model_validate(row['graph']).symbols_only()
        completed = audit['status']=='valid_complete_graph'
        counts = audit['symbolic_audit']['counts'] if completed else {}
        nonempty = completed and bool(audit['prediction']['nodes'])
        records.append(dict(id=row['id'],family=row['source_group'],total=1,complete=int(completed),
                            complete_nonempty=int(nonempty),matched=counts.get('matched_edges',0),
                            supplied=len(reference.edges),matched_nodes=counts.get('matched_label_nodes',0),
                            supplied_nodes=len(reference.nodes)))
    panel_metrics = {
        name:family_interval(records,num,den,SEED,10000)
        for name,num,den in (('completion','complete','total'),('nonempty_completion','complete_nonempty','total'),
                             ('positive_edge_coverage','matched','supplied'),('label_node_coverage','matched_nodes','supplied_nodes'))
    }
    roles = []
    for row in role_panel:
        audit = audits[row['id']]
        metrics = {'outcome':'generation_failed'}
        if audit['status']=='valid_complete_graph':
            metrics = role_evidence(SceneGraph.model_validate(audit['prediction']),
                                    SceneGraph.model_validate(row['graph']),reviews[row['id']])
        roles.append({'id':row['id'],'family':row['source_group'],**metrics})
    return {'random_panel':panel_metrics,'random_records':records,'reviewed_swaps':roles,
            'scope':'All attempted source positives are in coverage denominators. Role sensitivity uses exact '
                    'label-compatible injective alignment and cannot establish pixel-level endpoint grounding. '
                    'PSG annotations are partial and no natural precision score is reported.'}


def audit_arm(indexed, train, random_panel, role_panel, reviews, settings):
    name = 'indexed' if indexed else 'object'
    destination = DESTINATION/name
    destination.mkdir(exist_ok=False)
    deadline = time.monotonic()+MAX_SECONDS_PER_ARM
    guard = dict(settings,output_dir=str(destination))
    torch.manual_seed(SEED)
    memory_guard(guard)
    model = load_model(settings,SOURCE/'supervised_initialization.pt')
    if indexed:
        model.use_indexed_parser()
    model.enable_checkpointing()
    optimizer = make_optimizer(model,ARM,'parser',settings['learning_rate'])
    order = list(train)
    random.Random(SEED).shuffle(order)
    for step,row in enumerate(order,1):
        if time.monotonic()>deadline:
            raise TimeoutError(f'{name} parser exceeded its training allowance')
        native = feature_for(row,SOURCE,model.contract)
        update = warmstart_update(model,native,SceneGraph.model_validate(row['graph']),ARM,'parser',optimizer)
        if step%32==1 or step==len(order):
            memory_guard(guard)
            atomic_json(destination/'state.json',dict(stage='training',step=step,total=len(order),last_update=update))
    model.snapshot_reference(ARM)
    save_reset_checkpoint(destination/'epoch_1.pt',model,{'purpose':'natural_psg_parser_adaptation','updates':len(order)},
                          {'parser':optimizer})
    unique = {row['id']:row for row in random_panel+role_panel}
    rows = list(unique.values())
    def progress(index,total):
        atomic_json(destination/'state.json',dict(stage='free_running_audit',completed=index,total=total))
        if time.monotonic()>deadline:
            raise TimeoutError(f'{name} parser exceeded its audit allowance')
    model.eval()
    report = actual_predictions(model,rows,SOURCE,ARM,destination/'predictions',TOKEN_BUDGET,progress=progress)
    summary = summarize({row['id']:row for row in report['records']},random_panel,role_panel,reviews)
    summary['updates'] = len(order)
    summary['seconds'] = time.monotonic()-(deadline-MAX_SECONDS_PER_ARM)
    atomic_json(destination/'result.json',summary)
    atomic_json(destination/'state.json',dict(stage='completed'))
    return summary


def delta(object_arm: dict, indexed_arm: dict) -> dict:
    first, second = object_arm['random_records'], indexed_arm['random_records']
    if [(r['id'],r['family'],r['supplied']) for r in first] != [(r['id'],r['family'],r['supplied']) for r in second]:
        raise ValueError('Natural parser formats used different development panels')
    pairs = [dict(family=a['family'],completion_delta=b['complete_nonempty']-a['complete_nonempty'],
                  edge_delta=b['matched']-a['matched'],total=1,positive=a['supplied']) for a,b in zip(first,second)]
    return {'indexed_minus_object_nonempty_completion':family_interval(pairs,'completion_delta','total',SEED,10000),
            'indexed_minus_object_positive_edges':family_interval(pairs,'edge_delta','positive',SEED,10000)}


def run() -> dict:
    DESTINATION.mkdir(parents=True,exist_ok=False)
    settings = json.loads(SETTINGS.read_text())
    cohort = json.loads((COHORT/'manifest.json').read_text())
    flagged = json.loads((OUTPUT/'psg_role_quality.json').read_text())['cohorts']['pilot_training']['flagged_edges']
    reviews = json.loads((OUTPUT/'reviewed_natural_roles'/'decisions.json').read_text())['reviews']['psg']
    train = prepare_training_view(cohort['train'],flagged)
    random_panel,role_panel = select_development(cohort['development'],reviews)
    if {r['source_group'] for r in train} & {r['source_group'] for r in random_panel+role_panel}:
        raise ValueError('Natural parser development family overlaps training')
    atomic_json(DESTINATION/'protocol.json',{
        'train_ids':[r['id'] for r in train], 'random_development_ids':[r['id'] for r in random_panel],
        'reviewed_ids':[r['id'] for r in role_panel], 'seed':SEED, 'epoch_count':1,
        'token_budget_per_graph':TOKEN_BUDGET, 'max_seconds_per_arm':MAX_SECONDS_PER_ARM,
        'scope':'Same pretrained initialization, same natural PSG labels, same optimizer and feature caches. '
                'One reviewed training-edge omission. Parser wire format and corresponding prompt differ.',
    })
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    results = {}
    for name in ('object','indexed'):
        try:
            results[name] = audit_arm(name=='indexed',train,random_panel,role_panel,reviews,settings)
        except (TimeoutError, RuntimeError, ValueError) as error:
            atomic_json(DESTINATION/name/'failure.json',dict(error_type=type(error).__name__,error=str(error)))
            results[name] = {'error':str(error)}
        torch.cuda.empty_cache()
    if all('error' not in arm for arm in results.values()):
        results['paired_comparison'] = delta(results['object'],results['indexed'])
    atomic_json(DESTINATION/'result.json',results)
    return results


if __name__=='__main__':
    run()

"""Test free-running supervised parser readiness on controlled unseen role compositions."""
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_relational_compositions import DESTINATION as CACHE, make_manifest
from experiments.train_relational_residual import SETTINGS, load_model
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import GraphSampleError
from graphbind.relational_autoencoder import save_reset_checkpoint
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_optimization import make_optimizer, warmstart_update
from graphbind.relational_training import memory_guard
from graphbind.schema import SceneGraph
from graphbind.symbolic_audit import symbolic_alignment

DESTINATION = OUTPUT/'controlled_parser_readiness'
TOKEN_BUDGET = 640
EPOCHS = 3
FAMILIES_PER_EVAL = 12
MAX_SECONDS = 1080


def select_pairs(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row['source_group']].append(row)
    selected = sorted(groups)
    random.Random(SEED).shuffle(selected)
    return [row for family in selected[:FAMILIES_PER_EVAL] for row in groups[family]]


def roles(graph: SceneGraph, predicate: str) -> set[tuple]:
    info = {n.id: (n.label,tuple(sorted(n.attributes))) for n in graph.nodes}
    return {(info[e.source],info[e.target]) for e in graph.edges if e.status=='present' and e.predicate==predicate}


@torch.no_grad()
def audit(model, rows, stage, max_deadline, destination):
    model.eval()
    records = []
    for row in rows:
        if time.monotonic() > max_deadline:
            raise TimeoutError('Parser development trial exceeded its bounded runtime')
        expected = SceneGraph.model_validate(row['graph'])
        native = feature_for(row, CACHE, model.contract)
        observed = {'id':row['id'], 'family':row['source_group'], 'total':1,
                    'complete':0, 'exact':0, 'inventory_exact':0, 'holding_exact':0, 'wearing_exact':0,
                    'edge_matched':0, 'edge_total':len(expected.edges), 'reference':expected.model_dump()}
        try:
            graph, trace = model.generate_graph(native, 'spatial', sample=False, token_budget=TOKEN_BUDGET)
            got = symbolic_alignment(graph, expected)
            observed.update(complete=1, prediction=graph.model_dump(), output_tokens=len(trace.tokens),
                            exact=int(canonical_graph_json(graph)==canonical_graph_json(expected)),
                            inventory_exact=int(canonical_graph_json(graph,False)==canonical_graph_json(expected,False)),
                            holding_exact=int(roles(graph,'holding')==roles(expected,'holding')),
                            wearing_exact=int(roles(graph,'wearing')==roles(expected,'wearing')),
                            edge_matched=got['counts']['matched_edges'])
        except (GraphSampleError, ValueError, TypeError) as error:
            observed.update(error=str(error), raw_prefix=model.controller.last_generation.get('text'),
                            output_tokens=len(model.controller.last_generation.get('tokens',[])))
        records.append(observed)
        atomic_json(destination/f'{stage}_records.json',records)
    return {**{metric: family_interval(records,metric,'total',SEED,10000)
               for metric in ('complete','exact','inventory_exact','holding_exact','wearing_exact')},
            'scoped_positive_coverage':family_interval(records,'edge_matched','edge_total',SEED,10000),
            'records':len(records), 'token_budget':TOKEN_BUDGET}



@torch.no_grad()
def check_indexed_policy(model, rows: list[dict], deadline: float, destination: Path) -> None:
    """Exercise sampled trajectories and teacher-forced conditional likelihood with the new wire."""
    model.eval()
    attempts = []
    for row in rows[:3]:
        if time.monotonic() > deadline:
            break
        native = feature_for(row, CACHE, model.contract)
        try:
            graph, trace = model.generate_graph(native, 'spatial', sample=True, temperature=.7, token_budget=TOKEN_BUDGET)
        except (GraphSampleError, ValueError, TypeError) as error:
            attempts.append({'record': row['id'], 'status': 'invalid', 'error': str(error),
                             'prefix': model.controller.last_generation.get('text')})
            continue
        current = model.policy_log_probs(native, 'spatial', trace)
        reference = model.policy_log_probs(native, 'spatial', trace, reference=True)
        if current.shape != trace.tokens.shape or not torch.isfinite(current).all():
            raise ValueError('Indexed policy likelihood is not finite and token aligned')
        difference = float((current-reference).abs().max())
        if difference > 1e-6:
            raise ValueError('Indexed parser and its exact reference snapshot differ on the same sampled tokens')
        attempts.append({'record': row['id'], 'status': 'passed', 'tokens_including_eos': len(trace.tokens),
                         'max_reference_log_probability_difference': difference,
                         'conditional_log_probability_sum': float(current.sum()), 'graph': graph.model_dump()})
    atomic_json(destination/'indexed_sampled_policy.json', {
        'attempts': attempts, 'complete_valid': sum(a['status']=='passed' for a in attempts),
        'scope': 'Sampled TRAIN trajectories and exact grammar-conditioned log probabilities. No optimizer update.',
    })


def run(indexed: bool = False) -> None:
    destination = OUTPUT/'controlled_indexed_parser_readiness' if indexed else DESTINATION
    destination.mkdir(parents=True, exist_ok=False)
    settings = json.loads(SETTINGS.read_text())
    manifest = make_manifest()
    train, seen, unseen = (manifest['splits'][split] for split in ('train','seen_codes','unseen_codes'))
    panels = {'seen_codes':select_pairs(seen), 'unseen_codes':select_pairs(unseen)}
    deadline = time.monotonic()+MAX_SECONDS
    atomic_json(destination/'protocol.json',dict(epochs=EPOCHS,token_budget=TOKEN_BUDGET,seed=SEED,
                 parser_format='indexed_graph_v1' if indexed else 'object_graph_v1',
                 train_ids=[r['id'] for r in train], panels={k:[r['id'] for r in v] for k,v in panels.items()},
                 gate='On the whole-graph holdout, at least 95% complete and a family CI lower > 0.75 '
                      'for the exact holding role and > 0.75 for the attributed inventory.'))
    guard = dict(settings, output_dir=str(destination))
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    try:
        memory_guard(guard)
        model = load_model(settings, SOURCE/'supervised_initialization.pt')
        if indexed:
            model.use_indexed_parser()
        start = {name:audit(model, rows[:4], f'before_{name}', deadline, destination) for name,rows in panels.items()}
        atomic_json(destination/'before_metrics.json',start)
        model.enable_checkpointing()
        optimizer = make_optimizer(model,'spatial','parser',settings['learning_rate'])
        for epoch in range(EPOCHS):
            order = list(train)
            random.Random(SEED+epoch).shuffle(order)
            for step,row in enumerate(order,start=1):
                if time.monotonic()>deadline:
                    raise TimeoutError('Parser training exhausted its wall time')
                native = feature_for(row,CACHE,model.contract)
                metrics = warmstart_update(model,native,SceneGraph.model_validate(row['graph']),'spatial','parser',optimizer)
                if step%32==1 or step==len(order):
                    memory_guard(guard)
                    atomic_json(destination/'state.json',dict(stage='training', epoch=epoch+1,
                                step=step,total=len(order),last_update=metrics))
            model.snapshot_reference('spatial')
            save_reset_checkpoint(destination/f'epoch_{epoch+1}.pt',model,
                                  {'purpose':'controlled_role_parser_warmstart','epoch':epoch+1},
                                  {'parser':optimizer})
        development = {name:audit(model, rows, f'after_{name}', deadline, destination) for name,rows in panels.items()}
        actual = development['unseen_codes']
        passed = (actual['complete']['estimate']>=.95 and actual['holding_exact']['ci95'][0]>.75
                  and actual['inventory_exact']['ci95'][0]>.75)
        atomic_json(destination/'result.json',dict(before_preview=start,development=development,
                                                 updates=len(train)*EPOCHS,pass_unseen_parser=passed))
        if indexed:
            check_indexed_policy(model, train, deadline, destination)
        atomic_json(destination/'state.json',dict(stage='completed',pass_unseen_parser=passed))
    except BaseException as error:
        atomic_json(destination/'failure.json',dict(error_type=type(error).__name__,error=str(error)))
        raise


if __name__=='__main__':
    run()

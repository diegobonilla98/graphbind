"""Warm-start free native generation with both controlled holder possibilities equally likely."""
from collections import defaultdict
import json
import random
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.probe_controlled_native_exploration import CACHE, PARSER, locked_rows
from experiments.probe_controlled_native_warmstart_window import (
    SAMPLES, sample, screen, restore_parser, state_for_parser,
)
from experiments.train_relational_residual import SETTINGS, load_model
from graphbind.image_data import atomic_json
from graphbind.json_grammar import JSONGrammar
from graphbind.relational_autoencoder import load_reset_checkpoint, save_reset_checkpoint
from graphbind.relational_evaluation import feature_for
from graphbind.relational_optimization import make_optimizer
from graphbind.schema import SceneGraph

OUT = OUTPUT/'controlled_native_neutral_start'
MILESTONES = (8,16,32,48,72,96)
TEMPERATURE = .7
CAP_SECONDS = 335


def selection(scored):
    masses = [min(c['values'][str(TEMPERATURE)].values()) for c in scored['cases']]
    return {'threshold_cases':sum(p>=.12 for p in masses),'average_smaller_mass':sum(masses)/len(masses),
            'smaller_exact_string_mass':masses}


def balance_update(model,native,alternatives,optimizer):
    optimizer.zero_grad(set_to_none=True)
    terms = []
    with model.adapter('spatial_parser'):
        for graph in alternatives:
            loss = model.supervised_parser_loss(native,graph,'spatial')
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite role-neutral warm-start loss')
            (loss/2).backward()
            terms.append(float(loss.detach()))
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters_for('spatial','parser'),1.,error_if_nonfinite=True)
    optimizer.step()
    return {'candidate_losses':terms,'gradient_norm':float(gradient)}


def run():
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    locked = locked_rows()['train']
    excluded = {row['source_group'] for row in locked}
    queue = [row for row in json.loads((CACHE/'manifest.json').read_text())['splits']['train']
             if row['source_group'] not in excluded]
    graph = {(r['source_group'],r['variant']):SceneGraph.model_validate(r['graph']) for r in queue}
    if len(graph)!=len(queue):
        raise ValueError('Controlled supervised initialization requires distinct holder variants within each family')
    random.Random(SEED+593).shuffle(queue)
    origin = PARSER.with_name('epoch_1.pt')
    atomic_json(OUT/'protocol.json',{'training_ids':[r['id'] for r in queue[:max(MILESTONES)]],
        'screen_ids':[r['id'] for r in locked],'origin':str(origin),'milestones':MILESTONES,'temperature':TEMPERATURE,
        'scope':'An explicitly role-neutral controlled warm start, used only to initialize syntax and explore the '
                'actor. Both complete target graphs are assigned equal CE weight. They differ only in which '
                'person holds the cup. The foil is deliberately visited and is not a positive truth annotation. '
                'Free sampling can emit any valid indexed graph without a provided inventory, prefix or candidate list.',
        'goal':'At least 12 of 16 complete free samples and at least two TRAIN images sampling both exact roles.'})
    settings = json.loads(SETTINGS.read_text())
    model = load_model(settings,SOURCE/'supervised_initialization.pt')
    model.use_indexed_parser()
    load_reset_checkpoint(origin,model,restore_rng=False)
    eos = model.base.generation_config.eos_token_id
    eos = [eos] if isinstance(eos,int) else eos
    grammar = JSONGrammar(model.controller.processor.tokenizer,eos).prefix_function(model.schema)
    model.enable_checkpointing()
    torch.manual_seed(SEED)
    optimizer = make_optimizer(model,'spatial','parser',settings['learning_rate'])
    best_hint,best_params,best_step = (-1,-1.),None,None
    trace,scans = [],{}
    for step,row in enumerate(queue[:max(MILESTONES)],start=1):
        if time.monotonic()>=started+CAP_SECONDS-120 and best_params is not None:
            break
        alternatives = [graph[row['source_group'],k] for k in (0,1)]
        cache = feature_for(row,CACHE,model.contract)
        stats = balance_update(model,cache,alternatives,optimizer)
        trace.append({'step':step,'id':row['id'],**stats})
        if step not in MILESTONES:
            continue
        model.eval()
        outcomes = screen(model,locked,grammar,eos[0])
        hint = selection(outcomes)
        scans[str(step)] = {'likelihoods':outcomes,'selection':hint}
        atomic_json(OUT/'likelihood_screen.json',scans)
        atomic_json(OUT/'short_supervision.json',trace)
        ranking = (hint['threshold_cases'],hint['average_smaller_mass'])
        if ranking>best_hint:
            best_hint,best_params,best_step = ranking,state_for_parser(model),step
        if hint['threshold_cases']==len(locked):
            break
        model.base.model.language_model.train()
    atomic_json(OUT/'short_supervision.json',trace)
    restore_parser(model,best_params)
    model.snapshot_reference('spatial')
    model.eval()
    save_reset_checkpoint(OUT/'candidate.pt',model,{'purpose':'role_neutral_controlled_warmstart','chosen_step':best_step})
    atomic_json(OUT/'selection.json',{'selected_step':best_step,**scans[str(best_step)]['selection']})
    attempts = sample(model,locked,TEMPERATURE,started+CAP_SECONDS,output=OUT)
    statuses = defaultdict(set)
    for draw in attempts:
        statuses[draw['id']].add(draw['status'])
    mixed = sum({'correct','pure_holding_swap'}<=values for values in statuses.values())
    good = sum(row['status']!='failed' for row in attempts)
    result = {'chosen_step':best_step,'actual_supervised_updates':len(trace),'temperature':TEMPERATURE,
              'complete':good,'mixed_role_images':mixed,'attempted':len(attempts),'scheduled':len(locked)*SAMPLES,
              'gate_pass':len(attempts)==len(locked)*SAMPLES and good>=12 and mixed>=2,
              'seconds':time.monotonic()-started}
    atomic_json(OUT/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps(run(),indent=2))

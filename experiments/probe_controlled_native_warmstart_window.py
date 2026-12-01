"""Locate a native checkpoint with usable completion and holding-edge exploration."""
from collections import defaultdict
import json
from math import exp
import random
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.probe_controlled_native_candidate_mass import string_mass
from experiments.probe_controlled_native_exploration import CACHE, PARSER, TEMPERATURES, TOKEN_CAP, locked_rows
from experiments.train_relational_residual import SETTINGS, load_model
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.indexed_graph import indexed_graph_json
from graphbind.json_grammar import JSONGrammar
from graphbind.latent_graph_lm import GraphSampleError
from graphbind.relational_autoencoder import load_reset_checkpoint, save_reset_checkpoint
from graphbind.relational_evaluation import feature_for
from graphbind.relational_optimization import make_optimizer, warmstart_update
from graphbind.schema import SceneGraph

OUT = OUTPUT/'controlled_native_warmstart_window'
SHORT_STEPS = (12,24,48,72,108,144)
FLOOR = .002
SAMPLES = 4
TIME_CAP = 440


@torch.no_grad()
def screen(model, rows, grammar, eos):
    wires = {(r['source_group'],r['variant']):indexed_graph_json(SceneGraph.model_validate(r['graph'])) for r in rows}
    records = []
    for row in rows:
        cache = feature_for(row,CACHE,model.contract)
        a,b = (wires[row['source_group'],k] for k in (row['variant'],1-row['variant']))
        correct = string_mass(model,cache,a,eos,grammar)
        wrong = string_mass(model,cache,b,eos,grammar)
        records.append({'id':row['id'],'values':{t:{'correct_string_p':exp(correct[t]),'foil_string_p':exp(wrong[t])}
                                                    for t in correct}})
    choice = []
    for t in map(str,TEMPERATURES):
        cases = [row['values'][t] for row in records]
        qualified = sum(row['correct_string_p']>=.15 and row['foil_string_p']>=FLOOR for row in cases)
        score = sum(row['correct_string_p']*row['foil_string_p'] for row in cases)/len(cases)
        choice.append({'temperature':float(t),'qualified_images':qualified,'mean_product':score})
    return {'cases':records,'settings':choice,'choice':max(choice,key=lambda row:(row['qualified_images'],row['mean_product']))}


def state_for_parser(model):
    return [p.detach().cpu().clone() for p in model.parameters_for('spatial','parser')]


@torch.no_grad()
def restore_parser(model, state):
    for parameter,value in zip(model.parameters_for('spatial','parser'),state,strict=True):
        parameter.copy_(value)


@torch.no_grad()
def sample(model, rows, temperature, deadline, *, output=OUT):
    ideal = {(r['source_group'],r['variant']):canonical_graph_json(SceneGraph.model_validate(r['graph'])) for r in rows}
    attempts = []
    # Draw number is outermost so a wall-clock cap covers all four inputs before repeat draws.
    for draw in range(SAMPLES):
        for i,row in enumerate(rows):
            if time.monotonic()>=deadline:
                return attempts
            seed = SEED+7922+draw*len(rows)+i
            torch.manual_seed(seed)
            rec = feature_for(row,CACHE,model.contract)
            correct,foil = (ideal[row['source_group'],i] for i in (row['variant'],1-row['variant']))
            r = {'id':row['id'],'family':row['source_group'],'seed':seed,'draw':draw}
            try:
                graph,trace = model.generate_graph(rec,'spatial',sample=True,temperature=temperature,token_budget=TOKEN_CAP)
                canonical = canonical_graph_json(graph)
                r.update(status='correct' if canonical==correct else 'pure_holding_swap' if canonical==foil else 'other_complete',
                         canonical_graph=canonical,tokens=len(trace.tokens))
            except (GraphSampleError,ValueError,TypeError) as error:
                r.update(status='failed',error=str(error),raw_prefix=model.controller.last_generation.get('text'))
            attempts.append(r)
            atomic_json(output/'attempts.json',attempts)
    return attempts


def run():
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    review = locked_rows()['train']
    excluded = {r['source_group'] for r in review}
    manifest = json.loads((CACHE/'manifest.json').read_text())['splits']
    trains = [r for r in manifest['train'] if r['source_group'] not in excluded]
    random.Random(SEED).shuffle(trains)
    atomic_json(OUT/'protocol.json',{'screening_ids':[r['id'] for r in review],'short_warmstart_schedule':SHORT_STEPS,
        'short_training_ids':[r['id'] for r in trains[:max(SHORT_STEPS)]],'temperature_grid':TEMPERATURES,
        'minimum_correct_string_mass':.15,'minimum_foil_string_mass':FLOOR,'selection':'Most qualifying TRAIN-screen '
        'images, then largest mean product of the exact correct and foil string probabilities. Historical snapshots '
        'were trained on all renders; the new short warmup excludes the screening families. The unseen split is untouched.',
        'free_sampling_gate':'At least 12 complete of 16 and at least one image with both of the exact canonical role '
        'alternatives observed. Candidate probabilities are teacher-forced diagnostics, not free samples.'})
    settings = json.loads(SETTINGS.read_text())
    model = load_model(settings,SOURCE/'supervised_initialization.pt')
    model.use_indexed_parser()
    original_parser = state_for_parser(model)
    eos = model.base.generation_config.eos_token_id
    eos = [eos] if isinstance(eos,int) else eos
    grammar = JSONGrammar(model.controller.processor.tokenizer,eos).prefix_function(model.schema)
    scans = {}
    state,chosen_label,best = None,None,(-1,-1.)

    def record(label):
        nonlocal state,chosen_label,best
        model.eval()
        report = screen(model,review,grammar,eos[0])
        scans[label] = report
        choice = report['choice']
        criterion = (choice['qualified_images'],choice['mean_product'])
        if criterion>best:
            state,chosen_label,best = state_for_parser(model),label,criterion
        atomic_json(OUT/'likelihood_screen.json',scans)

    for epoch in (1,2,3):
        load_reset_checkpoint(PARSER.with_name(f'epoch_{epoch}.pt'),model,restore_rng=False)
        record(f'historical_epoch_{epoch}')
    warmstart = []
    if best[0]<2:
        restore_parser(model,original_parser)
        model.enable_checkpointing()
        torch.manual_seed(SEED)
        optimizer = make_optimizer(model,'spatial','parser',settings['learning_rate'])
        for i,row in enumerate(trains[:max(SHORT_STEPS)],start=1):
            if time.monotonic()>=started+TIME_CAP-130:
                break
            native = feature_for(row,CACHE,model.contract)
            loss = warmstart_update(model,native,SceneGraph.model_validate(row['graph']),'spatial','parser',optimizer)
            warmstart.append({'id':row['id'],'step':i,**loss})
            if i in SHORT_STEPS:
                record(f'short_{i}')
                atomic_json(OUT/'short_supervision.json',warmstart)
                model.base.model.language_model.train()
    if warmstart:
        atomic_json(OUT/'short_supervision.json',warmstart)
    restore_parser(model,state)
    model.snapshot_reference('spatial')
    choice = scans[chosen_label]['choice']
    save_reset_checkpoint(OUT/'candidate.pt',model,{'purpose':'controlled_unrestricted_graph_window','chosen':chosen_label})
    atomic_json(OUT/'selection.json',{'candidate':chosen_label,'setting':choice})
    attempts = sample(model,review,choice['temperature'],started+TIME_CAP)
    by_id = defaultdict(set)
    for row in attempts:
        by_id[row['id']].add(row['status'])
    mixed = sum({'correct','pure_holding_swap'}<=statuses for statuses in by_id.values())
    complete = sum(row['status']!='failed' for row in attempts)
    result = {'chosen':chosen_label,'temperature':choice['temperature'],'attempted':len(attempts),
              'scheduled':len(review)*SAMPLES,'complete':complete,'mixed_role_images':mixed,
              'gate_pass':len(attempts)==len(review)*SAMPLES and complete>=12 and mixed>=1,
              'new_warmstart_steps':len(warmstart),'seconds':time.monotonic()-started}
    atomic_json(OUT/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps(run(),indent=2))

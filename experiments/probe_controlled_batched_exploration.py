"""Confirm role exploration on fresh families with true batched native graph sampling."""
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.probe_controlled_native_exploration import CACHE, TOKEN_CAP, locked_rows
from experiments.probe_controlled_native_neutral_start import OUT as NEUTRAL, TEMPERATURE
from experiments.train_relational_residual import SETTINGS, load_model
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.json_grammar import JSONGrammar
from graphbind.latent_graph_policy import GraphPolicyTrace
from graphbind.relational_autoencoder import load_reset_checkpoint
from graphbind.relational_evaluation import feature_for
from graphbind.schema import SceneGraph

OUT = OUTPUT/'controlled_batched_exploration'
SAMPLES = 4
FAMILIES = 4


@torch.no_grad()
def sampled_batch(model, record, seed, size=SAMPLES, *, verify_scores=True):
    """Return real traces from a single repeated-image generation, trimming only post-EOS padding."""
    torch.manual_seed(seed)
    controller = model.controller
    raw = model.parser_latents(record,'spatial')
    inputs = {name:value.to(controller.device).repeat(size,*(1,)*(value.ndim-1))
              for name,value in raw.tensors.items()}
    repeated = replace(raw,pooled=raw.pooled.repeat(size,1),deepstack=[x.repeat(size,1) for x in raw.deepstack])
    eos = controller.model.generation_config.eos_token_id
    eos = (eos,) if isinstance(eos,int) else tuple(eos)
    if controller.grammar is None:
        controller.grammar = JSONGrammar(controller.processor.tokenizer,list(eos))
    allowed = controller.grammar.prefix_function(model.schema)
    initial = inputs['input_ids'].shape[-1]
    started = time.monotonic()
    language = model.base.model.language_model
    was_training = language.training
    language.eval()
    try:
        with model.adapter('spatial_parser'),controller.cached_vision(repeated):
            native = controller.model.generate(**inputs,pixel_values=torch.zeros(1,device=controller.device),
                do_sample=True,temperature=TEMPERATURE,top_p=1.,top_k=0,use_cache=True,max_new_tokens=TOKEN_CAP,
                prefix_allowed_tokens_fn=allowed,return_dict_in_generate=True,output_scores=verify_scores)
    finally:
        language.train(was_training)
    if native.sequences.shape[0]!=size or controller.last_vision_cache_calls!=1:
        raise ValueError('Batch native decoding did not use exactly one copied vision cache')
    took = time.monotonic()-started
    resulting = []
    for i,tokens in enumerate(native.sequences[:,initial:].cpu()):
        stops = [k for k,token in enumerate(tokens.tolist()) if token in eos]
        stop = stops[0]+1 if stops else len(tokens)
        tokens = tokens[:stop]
        text = controller.processor.tokenizer.decode(tokens,skip_special_tokens=True)
        entry = {'sample':i,'tokens':tokens.tolist(),'text':text}
        if not stops:
            resulting.append((None,None,entry | {'failure':'no native EOS within cap'}))
            continue
        try:
            graph = model.indexed_format.parse(text)
        except (ValueError,TypeError) as error:
            resulting.append((None,None,entry | {'failure':str(error)}))
            continue
        trace = GraphPolicyTrace(raw,tokens,model.schema,TEMPERATURE,True)
        entry['graph'] = canonical_graph_json(graph)
        if verify_scores:
            official = torch.stack([native.scores[k][i].float().log_softmax(0)[token]
                                    for k,token in enumerate(tokens.tolist())])
            replay = model.policy_log_probs(record,'spatial',trace)
            if not torch.isfinite(official).all() or not torch.isfinite(replay).all():
                raise ValueError('Accepted native trajectory has nonfinite sample or replay scores')
            error = (official-replay).abs()
            entry |= {'sample_logp':float(official.sum()),'teacher_logp':float(replay.sum()),
                      'mean_logp_delta':float(error.mean()),'max_logp_delta':float(error.max())}
        resulting.append((graph,trace,entry))
    return resulting,took


def select_rows():
    splits = json.loads((CACHE/'manifest.json').read_text())['splits']
    excluded = {row['source_group'] for row in locked_rows()['train']}
    warm = json.loads((NEUTRAL/'short_supervision.json').read_text())
    by_id = {r['id']:r for r in splits['train']}
    excluded |= {by_id[row['id']]['source_group'] for row in warm}
    groups = defaultdict(list)
    for row in splits['train']:
        if row['source_group'] not in excluded:
            groups[row['source_group']].append(row)
    chosen = sorted(groups,key=lambda key:sha256(f'{SEED}:neutral-replication:{key}'.encode()).digest())[:FAMILIES]
    return [row for family in chosen for row in sorted(groups[family],key=lambda row:row['variant'])]


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    rows = select_rows()
    expected = {(r['source_group'],r['variant']):canonical_graph_json(SceneGraph.model_validate(r['graph'])) for r in rows}
    atomic_json(OUT/'protocol.json',{'ids':[r['id'] for r in rows],'temperature':TEMPERATURE,'samples':SAMPLES,
        'passes_if':'At least 6 of 8 images produce at least three complete graphs and at least 4 of 8 produce '
                    'both exact roles. All images are fresh to the neutral-warmup and screening stages, within '
                    'the original controlled TRAIN split. Historical supervised epoch one used TRAIN as usual.',
        'scope':'A confirmation panel with predeclared disjoint families. Actual full native free sampling with '
                'independent categorical draws. The target images, candidate graphs and labels are never passed as '
                'grammar constraints. Compare sampled cached log probabilities to full teacher-forced replays.'})
    model = load_model(json.loads(SETTINGS.read_text()),SOURCE/'supervised_initialization.pt')
    model.use_indexed_parser()
    load_reset_checkpoint(NEUTRAL/'candidate.pt',model,restore_rng=False)
    model.eval()
    results = []
    for i,row in enumerate(rows):
        record = feature_for(row,CACHE,model.contract)
        correct,wrong = (expected[row['source_group'],k] for k in (row['variant'],1-row['variant']))
        batch,took = sampled_batch(model,record,SEED+31014+i)
        reports = []
        for graph,_,attempt in batch:
            canonical = attempt.get('graph')
            label = 'correct' if canonical==correct else 'pure_holding_swap' if canonical==wrong else 'other_complete' if graph else 'failed'
            reports.append(attempt | {'status':label})
        counts = Counter(p['status'] for p in reports)
        results.append({'id':row['id'],'family':row['source_group'],'generation_seconds':took,'attempts':reports,
                        'counts':dict(counts),'complete':SAMPLES-counts['failed'],
                        'mixed':bool(counts['correct'] and counts['pure_holding_swap'])})
        atomic_json(OUT/'attempts.json',results)
    mixed,well_formed = sum(r['mixed'] for r in results),sum(r['complete']>=3 for r in results)
    final = {'gate_pass':mixed>=4 and well_formed>=6,'mixed_images':mixed,'substantial_completion_images':well_formed,
             'images':len(results),'complete_samples':sum(r['complete'] for r in results),'scheduled':SAMPLES*len(rows),
             'max_cached_teacher_logp_delta':max(a['max_logp_delta'] for r in results for a in r['attempts'] if 'graph' in a),
             'median_batch_seconds':sorted(r['generation_seconds'] for r in results)[len(results)//2],
             'seconds':time.monotonic()-started}
    atomic_json(OUT/'result.json',final)
    return final


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps(run(),indent=2))

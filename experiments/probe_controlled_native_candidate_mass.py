"""Measure exact indexed candidate-string mass without claiming free generated graphs."""
from collections import defaultdict
import json
from math import exp
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.probe_controlled_native_exploration import CACHE, PARSER, TEMPERATURES, locked_rows
from experiments.train_relational_residual import SETTINGS, load_model
from graphbind.image_data import atomic_json
from graphbind.indexed_graph import indexed_graph_json
from graphbind.json_grammar import JSONGrammar
from graphbind.relational_autoencoder import load_reset_checkpoint
from graphbind.relational_evaluation import feature_for
from graphbind.schema import SceneGraph

OUT = OUTPUT/'controlled_native_candidate_mass'


def string_mass(model, record, text, eos, allowed):
    tokenizer = model.controller.processor.tokenizer
    tokens = torch.tensor(tokenizer.encode(text,add_special_tokens=False)+[eos])
    latents = model.parser_latents(record,'spatial')
    prefix = latents.tensors['input_ids'][0].tolist()
    choices = []
    for t in tokens.tolist():
        matching = sorted(allowed(0,torch.tensor(prefix)))
        if t not in matching:
            raise ValueError('The supplied indexed string violates the exact native generation grammar')
        choices.append(matching)
        prefix.append(t)
    accum = torch.zeros(len(TEMPERATURES),device=model.controller.device,dtype=torch.float64)
    temperatures = torch.tensor(TEMPERATURES,device=accum.device)
    with model.adapter('spatial_parser'):
        hidden = model._teacher_hidden(record,'spatial',tokens,latents)
        for i,start in enumerate(range(0,len(tokens),16)):
            scores = model.base.lm_head(hidden[start:start+16]).float()
            for j,row in enumerate(scores):
                k = i*16+j
                valid = choices[k]
                selected = row[valid][:,None]/temperatures[None,:]
                accum += (selected[valid.index(int(tokens[k]))]-selected.logsumexp(0)).double()
    return {str(t):float(pair) for t,pair in zip(TEMPERATURES,accum,strict=True)}


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    model = load_model(json.loads(SETTINGS.read_text()),SOURCE/'supervised_initialization.pt')
    model.use_indexed_parser()
    load_reset_checkpoint(PARSER,model,restore_rng=False)
    model.eval()
    tokenizer = model.controller.processor.tokenizer
    eos = model.base.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos,int) else eos
    allowed = JSONGrammar(tokenizer,eos_ids).prefix_function(model.schema)
    scores = []
    for split,rows in locked_rows().items():
        by_key = {(r['source_group'],r['variant']):indexed_graph_json(SceneGraph.model_validate(r['graph'])) for r in rows}
        for row in rows:
            data = feature_for(row,CACHE,model.contract)
            key = row['source_group'],row['variant']
            alternate = row['source_group'],1-row['variant']
            reference = string_mass(model,data,by_key[key],eos_ids[0],allowed)
            foil = string_mass(model,data,by_key[alternate],eos_ids[0],allowed)
            pairs = {t:{'correct_logp':reference[t],'swap_logp':foil[t],'swap_log_odds':foil[t]-reference[t],
                        'swap_exact_string_probability':exp(foil[t])} for t in reference}
            scores.append({'split':split,'id':row['id'],'temperature':pairs})
            atomic_json(OUT/'scores.json',scores)
    grouped = defaultdict(list)
    for row in scores:
        for temp,d in row['temperature'].items():
            grouped[row['split'],temp].append(d)
    result = {'scope':'Teacher-forced native grammar-conditioned probability of two exact indexed JSON token sequences, '
                       'including one designated EOS token. Alternate serializations may represent the same graph, and '
                       'this is neither graph-marginal probability nor an actual sampled trajectory.',
              'summary':{f'{split}:{temp}':{'images':len(rows),'maximum_swap_string_probability':max(
                  row['swap_exact_string_probability'] for row in rows),'swap_log_odds_range':[
                  min(row['swap_log_odds'] for row in rows),max(row['swap_log_odds'] for row in rows)]}
                  for (split,temp),rows in grouped.items()},'records':scores,'seconds':time.monotonic()-started}
    atomic_json(OUT/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps(run()['summary'],indent=2))

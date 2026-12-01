"""Match joint and frozen-actor updates with explicit edge exploration from photographed inputs."""
from collections import defaultdict
import json
from pathlib import Path
import time

import torch
from torch import nn

from experiments.calibrate_relational_target import SEED
from experiments.probe_whatsup_free_graph import OUT as FREE, PROMPT, SCHEMA, TOKEN_CAP, parse
from experiments.probe_whatsup_joint import (DECODER_LR, REFERENCE_WEIGHT, OUT as PRIOR, SOURCE,
                                             TabletopDecoder, decoder_step, photo_graph, rank_hash)
from experiments.probe_whatsup_spatial import RELATIONS, reciprocal_graph
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import GraphSampleError, LatentGraphLM
from graphbind.latent_graph_policy import PolicyLowRank, adapters_enabled, attach_policy_adapters
from graphbind.relational_evaluation import family_interval
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.relational_optimization import valid_group_advantages

OUT = SOURCE/'edge_exploration'
ARMS = ('joint','decoder_only')
CHOICES = RELATIONS['clevr']
LETTERS = ('A','B','C','D')
EXPLORATION = .65
TEMPERATURE = 2.
DRAWS = 8
ACTOR_LR = 5e-5
HELD_PER_MOVER = 3
EDGE_QUESTION = (
    'Compare the two foreground objects in this tabletop photo. Use the camera viewpoint. '
    'Which description best distinguishes the spatial relation between the {first} and the {second}? '
    'A: the {first} is to the left of the {second}. '
    'B: the {first} is to the right of the {second}. '
    'C: the {first} is in front of the {second}. '
    'D: the {first} is behind the {second}. '
    'Answer with one letter: A, B, C or D.'
)


def lock(excluded_held=()):
    prior = json.loads((PRIOR/'protocol.json').read_text())
    registry = json.loads((SOURCE/'protocol.json').read_text())['rows']
    eligible = set(prior['reserved_held_families'])-set(excluded_held)
    by_mover = defaultdict(set)
    for row in registry:
        if row['subset']=='clevr' and row['family'] in eligible:
            by_mover[row['moving_label']].add(row['family'])
    chosen = set()
    for mover,families in sorted(by_mover.items()):
        if len(families)<HELD_PER_MOVER:
            raise ValueError(f'Too few fresh held families for mover {mover}')
        chosen.update(sorted(families,key=lambda x:rank_hash('edge-exploration-held',x))[:HELD_PER_MOVER])
    held = [r|{'cache_index':i} for i,r in enumerate(registry) if r['subset']=='clevr' and r['family'] in chosen]
    challenge = json.loads((PRIOR/'previously_inspected_challenge'/'protocol.json').read_text())['rows']
    train = prior['qualification']
    fit = prior['fit']
    groups = [{r['family'] for r in rows} for rows in (fit,train,held,challenge)]
    if sum(map(len,groups))!=len(set.union(*groups)):
        raise ValueError('The edge exploration panel overlaps fit, updates, or prior challenge')
    if {r['moving_label'] for r in held}&{r['moving_label'] for r in train+fit}:
        raise ValueError('A prespecified held mover crossed into TRAIN')
    return prior,fit,train,held,challenge


def coalesce(graphs):
    """Identify duplicate canonical graphs when both predicted object labels match."""
    by_key = {}
    indices = []
    for g in graphs:
        key = canonical_graph_json(g)
        if key not in by_key:
            by_key[key] = len(by_key),g
        indices.append(by_key[key][0])
    return [v[1] for v in by_key.values()],indices


def probabilities(logits, indices, *, explore):
    p = torch.softmax(logits/TEMPERATURE,dim=0)
    if explore:
        p = (1.-EXPLORATION)*p + EXPLORATION/len(p)
    index = torch.tensor(indices,device=logits.device)
    return p.new_zeros(max(indices)+1).scatter_add(0,index,p)


def letter_ids(controller):
    tokenizer = controller.processor.tokenizer
    out = [tokenizer.encode(letter,add_special_tokens=False) for letter in LETTERS]
    if any(len(x)!=1 for x in out) or len(set(x[0] for x in out))!=len(out):
        raise ValueError('The constrained direction actions must each be one distinct native token')
    return torch.tensor([x[0] for x in out],device=controller.device)


def next_letter_logits(controller,latents,ids,active):
    tensors = {k:v.to(controller.device) for k,v in latents.tensors.items()}
    with adapters_enabled(controller.model,active),controller.cached_vision(latents):
        hidden = controller.model.model(**tensors,pixel_values=torch.zeros(1,device=controller.device),
                                        use_cache=False,return_dict=True).last_hidden_state[0,-1]
        logits = controller.model.lm_head(hidden)[ids].float()
    if controller.last_vision_cache_calls!=1 or logits.shape!=(4,) or not torch.isfinite(logits).all():
        raise ValueError('The named edge policy did not consume the same frozen image tensor exactly once')
    return logits


def image_graph_space(controller,spec,cache,row):
    picture = SOURCE/'pixels'/row['name']
    record = extract_native_features(controller,picture,spec)
    if record.image_sha256!=row['sha256'] or not torch.equal(record.levels,cache['targets'][row['cache_index']]):
        raise ValueError(f'Input and reconstruction target differ for {row["name"]}')
    target = record.levels.to(device=controller.device,dtype=torch.float32)
    inventory_prompt = controller.retask(record.latents,PROMPT)
    try:
        with adapters_enabled(controller.model,False):
            text,tokens = controller.generate_text(inventory_prompt,sample=False,token_budget=TOKEN_CAP,
                                                   chunk_tokens=TOKEN_CAP,output_schema=SCHEMA)
        inventory = sorted(n.label for n in parse(text).nodes)
    except (GraphSampleError,ValueError,TypeError) as exc:
        return target,[],[],None,{'valid':False,'failure':str(exc),
                                 'raw':controller.last_generation.get('text'),'inventory':[]}
    # The edge generated during inventory readout does not enter the edge policy.
    legal = [reciprocal_graph(*inventory,relation) for relation in CHOICES]
    graphs,indices = coalesce(legal)
    question = EDGE_QUESTION.format(first=inventory[0],second=inventory[1])
    latents = controller.retask(record.latents,question)
    return target,graphs,indices,latents,{'valid':True,'inventory':inventory,'raw':text,'tokens':tokens.tolist()}


def draw(p, uniforms):
    above = uniforms.to(device=p.device)
    return torch.searchsorted(p.detach().cumsum(0),above).clamp_max(len(p)-1)


def one_update(controller,actor,ids,dec,heads,optimizers,cache,spec,row,i,training_seed):
    target,graphs,indices,context,inventory = image_graph_space(controller,spec,cache,row)
    record = {'name':row['name'],'family':row['family'],'inventory':inventory,'matched_step':False}
    if not inventory['valid']:
        return record
    with torch.no_grad():
        terms = dec.terms(graphs)
        ref = probabilities(next_letter_logits(controller,context,ids,False),indices,explore=True)
        costs = {arm:dec.loss(terms,heads[arm],target) for arm in ARMS}
    logits = next_letter_logits(controller,context,ids,True)
    policy = probabilities(logits,indices,explore=True)
    uniforms = torch.rand(DRAWS,generator=torch.Generator().manual_seed(training_seed+1000+i))
    samples = {'joint':draw(policy,uniforms),'decoder_only':draw(ref,uniforms)}
    if i==0 and not torch.equal(policy.detach(),ref):
        raise ValueError('Initial adapter must exactly reproduce the frozen policy')
    p = policy.log()[samples['joint']]
    r = ref.log()[samples['joint']]
    m = costs['joint'][samples['joint']]
    adv = valid_group_advantages(m,p,r,REFERENCE_WEIGHT)
    optimizers['actor'].zero_grad(set_to_none=True)
    loss = (adv*p).mean()
    loss.backward()
    norm = float(nn.utils.clip_grad_norm_(actor,1.,error_if_nonfinite=True))
    if norm>0:
        optimizers['actor'].step()
    # Both decoders receive precisely the graphs their own stochastic arm drew.
    dec_results = {}
    for arm in ARMS:
        idx = samples[arm]
        active_terms = terms[0][idx],terms[1][idx]
        pre_update = costs[arm][idx]
        dec_results[arm] = decoder_step(dec,active_terms,heads[arm],optimizers[arm],target,pre_update)
    record.update(matched_step=True,candidate_graphs=[canonical_graph_json(g) for g in graphs],
                  alternative_action_map=indices,uniforms=uniforms.tolist(),
                  sampled_indices={arm:s.tolist() for arm,s in samples.items()},
                  all_costs={arm:c.tolist() for arm,c in costs.items()},
                  sampled_costs={arm:costs[arm][s].tolist() for arm,s in samples.items()},
                  frozen_probabilities=ref.tolist(),active_probabilities=policy.detach().tolist(),
                  advantage=adv.tolist(),actor_gradient_norm=norm,decoders=dec_results)
    return record


@torch.no_grad()
def evaluate(panel,controller,spec,cache,ids,decoder,heads,rows):
    proof = []
    start = time.monotonic()
    for i,row in enumerate(rows):
        target,graphs,indices,context,inv = image_graph_space(controller,spec,cache,row)
        baseline = decoder.baseline(target)
        truth = canonical_graph_json(photo_graph(row))
        arms = {}
        if inv['valid']:
            terms = decoder.terms(graphs)
            codes = [canonical_graph_json(g) for g in graphs]
            costs = {arm:decoder.loss(terms,heads[arm],target) for arm in ARMS}
            for arm in ARMS:
                p = probabilities(next_letter_logits(controller,context,ids,arm=='joint'),indices,explore=False)
                best = int(p.argmax())
                other = next(x for x in ARMS if x!=arm)
                arms[arm] = {'p':p.tolist(),'graph':codes[best],'exact':codes[best]==truth,
                             'truth_probability':float(p[codes.index(truth)]) if truth in codes else 0.,
                             'loss':float(costs[arm][best]),'expected':float(p@costs[arm]),
                             'cross_decoder_expected':float(p@costs[other]),'all_costs':costs[arm].tolist()}
        else:
            codes = []
            arms = {arm:{'p':[],'graph':None,'exact':False,'truth_probability':0.,'loss':baseline,
                         'expected':baseline,'cross_decoder_expected':baseline,'all_costs':[]} for arm in ARMS}
        proof.append({'family':row['family'],'name':row['name'],'truth':truth,'baseline':baseline,
                      'inventory':inv,'candidates':codes,'arms':arms})
        atomic_json(OUT/f'{panel}_predictions.json',proof)
        atomic_json(OUT/'state.json',{'stage':panel,'scored':i+1,'total':len(rows),
                                     'seconds':time.monotonic()-start})
    return proof


def score(rows):
    by = {k:[] for k in ARMS}
    paired = []
    for row in rows:
        meta = {'family':row['family'],'base':row['baseline'],'n':1}
        a,b = (row['arms'][x] for x in ARMS)
        for variant,v in zip(ARMS,(a,b),strict=True):
            by[variant].append(meta|{'exact':v['exact'],'mass':v['truth_probability'],
                                     'fve':row['baseline']-v['loss'],'efve':row['baseline']-v['expected']})
        paired.append(meta|{'expected_fve_delta':b['expected']-a['expected'],
                           'fve_delta':b['loss']-a['loss'],
                           'mass_delta':a['truth_probability']-b['truth_probability'],
                           'exact_delta':int(a['exact'])-int(b['exact']),
                           'policy_only_delta':b['expected']-a['cross_decoder_expected'],
                           'decoder_only_delta':b['expected']-b['cross_decoder_expected']})
    primary = {arm:{'exact':sum(row['exact'] for row in values),'n':len(values),
                    'expected_fve':family_interval(values,'efve','base',SEED,3000),
                    'map_fve':family_interval(values,'fve','base',SEED,3000),
                    'mean_gold_probability':family_interval(values,'mass','n',SEED,3000)}
               for arm,values in by.items()}
    gain = {k:family_interval(paired,k,'n' if k.endswith(('mass_delta','exact_delta')) else 'base',SEED,3000)
            for k in ('expected_fve_delta','fve_delta','mass_delta','exact_delta','policy_only_delta','decoder_only_delta')}
    inventory = sum(row['truth'] in row['candidates'] for row in rows)
    return {'arms':primary,'paired':gain,'valid_inventory_reads':sum(r['inventory']['valid'] for r in rows),
            'gold_in_predicted_inventory':inventory}


def run(*, training_seed=SEED, excluded_held=(), repeat_protocol=None):
    OUT.mkdir(exist_ok=False)
    start = time.monotonic()
    prior,fit,train,held,challenge = lock(excluded_held)
    spec = NativeFeatureContract()
    target_path = SOURCE/'qwen_native.pt'
    if image_sha256(target_path)!=prior['target_sha256']:
        raise ValueError('Reconstruction target changed after the parent pilot')
    cache = torch.load(target_path,map_location='cpu',weights_only=True,mmap=True)
    if cache['contract']!=spec.fingerprint() or any(cache['sha256'][r['cache_index']]!=r['sha256']
                                                   for r in fit+train+held+challenge):
        raise ValueError('Selected photos disagree with the full registered native feature contract')
    atomic_json(OUT/'protocol.json',{'fit':fit,'train':train,'fresh_held':held,'known_challenge':challenge,
      'parent_protocol_sha256':image_sha256(PRIOR/'protocol.json'),'target_sha256':prior['target_sha256'],
      'source_sha256':image_sha256(Path(__file__)),'train_draws':DRAWS,'train_uniform_mix':EXPLORATION,
      'training_seed':training_seed,'excluded_held_families':sorted(excluded_held),
      'initial_edge_experiment_protocol_sha256':image_sha256(repeat_protocol) if repeat_protocol else None,
      'temperature':TEMPERATURE,'held_uniform_mix':0.,'actor_lr':ACTOR_LR,'decoder_lr':DECODER_LR,
      'reference_weight':REFERENCE_WEIGHT,'inventory_prompt':PROMPT,'question':EDGE_QUESTION,
      'scope':'Factorized diagnostic. A frozen image-only reader proposes two object names. The actor draws '
              'an edge among four relations using the same image activation, with a declared uniform mixture '
              'during training. Duplicate canonical graphs are coalesced before drawing and scoring. No '
              'provided labels or target relation reach either policy. Both full-tensor decoders consume '
              'only sampled canonical graphs. Each update uses eight independent draws with common random '
              'uniforms across arms. Evaluate the exact categorical expectation without the training mix. '
              'The prior-challenge families are a separate, previously inspected development panel.'})
    settings = json.loads(SETTINGS.read_text())
    controller = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                              local_model_path=settings['local_model_path'])
    torch.manual_seed(training_seed)
    if attach_policy_adapters(controller.model.model.language_model,rank=8)<1:
        raise ValueError('No trainable attention adapters')
    actor = [p for module in controller.model.modules() if isinstance(module,PolicyLowRank)
             for p in (module.lora_a,module.lora_b)]
    initial = [p.detach().cpu().clone() for p in actor]
    ids = letter_ids(controller)
    decoder = TabletopDecoder(fit,cache['targets'][[r['cache_index'] for r in fit]],controller.device)
    heads = {arm:nn.Parameter(torch.zeros(5,decoder.size,device=controller.device)) for arm in ARMS}
    optimizers = {k:torch.optim.AdamW(params,lr=lr,weight_decay=0.,fused=True)
                  for k,params,lr in [('actor',actor,ACTOR_LR)]+[(a,[h],DECODER_LR) for a,h in heads.items()]}
    updates = []
    for i,row in enumerate(train):
        update = one_update(controller,actor,ids,decoder,heads,optimizers,cache,spec,row,i,training_seed)
        updates.append(update)
        atomic_json(OUT/'training.json',updates)
        atomic_json(OUT/'state.json',{'stage':'training','attempted':i+1,'matched':sum(u['matched_step'] for u in updates)})
    current = [p.detach().cpu() for p in actor]
    cp = OUT/'checkpoint.pt'
    torch.save({'actor':current,'heads':{k:p.detach().cpu() for k,p in heads.items()},
                'optimizers':{k:o.state_dict() for k,o in optimizers.items()},
                'rng_cpu':torch.random.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),
                'contract':spec.fingerprint()},cp)
    panels = {}
    for panel,rows in [('fresh_held',held),('known_challenge',challenge)]:
        panels[panel] = score(evaluate(panel,controller,spec,cache,ids,decoder,heads,rows))
    result = {'status':'complete','matched_updates':sum(u['matched_step'] for u in updates),
              'edge_varying_joint_updates':sum(len(set(u['sampled_indices']['joint']))>1 for u in updates if u['matched_step']),
              'cost_varying_joint_updates':sum(max(u['sampled_costs']['joint'])>min(u['sampled_costs']['joint'])
                                              for u in updates if u['matched_step']),
              'actor_steps':sum(u.get('actor_gradient_norm',0)>0 for u in updates),
              'actor_max_parameter_delta':max(float((a-b).abs().max()) for a,b in zip(current,initial,strict=True)),
              'panels':panels,'checkpoint_sha256':image_sha256(cp),'elapsed_seconds':time.monotonic()-start}
    atomic_json(OUT/'result.json',result)
    atomic_json(OUT/'state.json',{'stage':'complete'})


def replicate():
    global OUT
    first = OUT
    protocol = first/'protocol.json'
    held = json.loads(protocol.read_text())['fresh_held']
    OUT = SOURCE/'edge_exploration_replication'
    try:
        run(training_seed=SEED+67157,excluded_held={r['family'] for r in held},repeat_protocol=protocol)
    finally:
        OUT = first


if __name__=='__main__':
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    run()

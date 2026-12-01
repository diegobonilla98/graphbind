"""Bounded matched parser-plus-decoder updates on the photographed spatial control."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from torch import nn

from experiments.calibrate_relational_target import SEED
from experiments.probe_whatsup_free_graph import OUT as FREE, PROMPT, SCHEMA, TOKEN_CAP, parse
from experiments.probe_whatsup_spatial import ALPHA, OUT as SOURCE, RELATIONS, reciprocal_graph, symbols
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json, graph_wire
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import GraphSampleError, LatentGraphLM
from graphbind.latent_graph_policy import (GraphPolicyTrace, PolicyLowRank, adapters_enabled,
                                         attach_policy_adapters, conditional_token_log_probs)
from graphbind.relational_evaluation import family_interval
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.relational_optimization import valid_group_advantages
from graphbind.schema import SceneGraph

OUT = SOURCE/'matched_joint'
HELD_FOLD = 2
HELD_FAMILIES = 3
QUAL_PHOTOS = 10
UPDATES = 6
GROUP = 3
HELD_SAMPLES = 2
TEMPERATURE = 1.05
ACTOR_LR = 1e-5
DECODER_LR = 3e-4
REFERENCE_WEIGHT = .01
MIN_SPREAD = .015
ARMS = ('joint','decoder_only')


def photo_graph(row: dict) -> SceneGraph:
    return reciprocal_graph(row['moving_label'],row['anchor_label'],row['predicate'])


def rank_hash(key: str, value: str) -> str:
    return sha256(f'{SEED}:tabletop-joint:{key}:{value}'.encode()).hexdigest()


def lock_rows() -> tuple[dict,list[dict],list[dict],list[dict],list[dict]]:
    registry_path = SOURCE/'protocol.json'
    prior_path = FREE/'protocol.json'
    source = json.loads(registry_path.read_text())
    prior = json.loads(prior_path.read_text())
    if prior['source_sha256']!=image_sha256(registry_path):
        raise ValueError('The free-graph trial references a different tabletop registry')
    seen = {r['family'] for r in prior['held']}
    groups = defaultdict(list)
    for i,r in enumerate(source['rows']):
        if r['subset']=='clevr' and r['family'] not in seen:
            groups[r['family']].append(r | {'cache_index':i})
    if not all(len(group)==4 for group in groups.values()):
        raise ValueError('All object-pair families require the four actual arrangements')
    held_pool = [k for k,r in groups.items() if r[0]['moving_label_fold']==HELD_FOLD]
    train_pool = [k for k,r in groups.items() if r[0]['moving_label_fold']!=HELD_FOLD]
    held_ids = sorted(held_pool,key=lambda k:rank_hash('held',k))[:HELD_FAMILIES]
    schedule = sorted(train_pool,key=lambda k:rank_hash('candidate',k))[:QUAL_PHOTOS]
    if len(set(held_ids))!=HELD_FAMILIES or len(schedule)!=QUAL_PHOTOS:
        raise ValueError('Insufficient independent families for the declared pilot')
    fit = [r for k in train_pool if k not in schedule for r in groups[k]]
    held = [r for k in held_ids for r in groups[k]]
    qual = [next(r for r in groups[k] if r['predicate']==RELATIONS['clevr'][i%4]) for i,k in enumerate(schedule)]
    fallback = [r for k in held_pool if k not in held_ids for r in groups[k]]
    if {r['moving_label'] for r in held}&{r['moving_label'] for r in fit+qual}:
        raise ValueError('A held moving category crossed into the fit or update schedule')
    if len({r['sha256'] for r in fit+held+qual+fallback})!=len(fit+held+qual+fallback):
        raise ValueError('Pixel identities overlap across fit, update, held or reserve')
    return prior,fit,qual,held,fallback


class TabletopDecoder:
    """Frozen ridge over fit graphs plus a trainable full-tensor graph residual."""
    def __init__(self, fit: list[dict], target: torch.Tensor, device: torch.device):
        described = [symbols(photo_graph(r),'bound_edge') for r in fit]
        self.keys = {key:i for i,key in enumerate(sorted({key for x in described for key in x}))}
        vectors = torch.stack([self.vector(x) for x in described])
        self.center = vectors.mean(0)
        self.fit = vectors-self.center
        kernel = self.fit @ self.fit.T
        penalty = ALPHA*kernel.diag().mean().clamp_min(1e-9)
        self.factor = torch.linalg.cholesky(kernel+penalty*torch.eye(len(fit),dtype=torch.float64))
        self.device = device
        self.targets = target.to(device=device,dtype=torch.float32).flatten(1)
        self.mean = self.targets.mean(0)
        numerator = sum(part.square().sum() for part in (x-self.mean for x in self.targets.split(16)))
        self.variance = (numerator/self.targets.numel()).clamp_min(1e-8)
        self.size = self.mean.numel()

    def vector(self, description) -> torch.Tensor:
        vec = torch.zeros(len(self.keys),dtype=torch.float64)
        for key,value in description.items():
            if key in self.keys:
                vec[self.keys[key]] = value
        return vec

    def terms(self, graphs: list[SceneGraph]) -> tuple[torch.Tensor,torch.Tensor]:
        query = torch.stack([self.vector(symbols(g,'bound_edge')) for g in graphs])
        cross = (query-self.center) @ self.fit.T
        coefficient = torch.cholesky_solve(cross.T,self.factor).T
        coefficient += (1.-coefficient.sum(1,keepdim=True))/len(self.fit)
        base = coefficient.to(device=self.device,dtype=torch.float32) @ self.targets
        factors = torch.zeros((len(graphs),5),device=self.device)
        factors[:,0] = 1
        for i,g in enumerate(graphs):
            # Only a canonical graph reaches this residual. IDs are canonical addresses.
            edge = graph_wire(g)['edges'][0]
            axis = RELATIONS['clevr'].index(edge['predicate'])
            factors[i,axis+1] = 1
        return base,factors

    def loss(self, terms, head: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        base,factors = terms
        output = base + factors @ head
        return (output-target.flatten()).square().mean(1)/self.variance

    def baseline(self, target: torch.Tensor) -> float:
        return float((self.mean-target.flatten()).square().mean()/self.variance)


def load_photo(controller, spec, cache, row):
    path = SOURCE/'pixels'/row['name']
    record = extract_native_features(controller,path,spec)
    if record.image_sha256!=row['sha256'] or not torch.equal(record.levels,cache['targets'][row['cache_index']]):
        raise ValueError(f'Full decoder target differs from the actual sampled policy input for {path.name}')
    return record.levels.to(device=controller.device,dtype=torch.float32),controller.retask(record.latents,PROMPT)


def proposals(controller, latents, prefix_seed: int, num: int, active: bool):
    graphs,traces,logs = [],[],[]
    with adapters_enabled(controller.model,active):
        for i in range(num):
            seed = prefix_seed+i
            torch.manual_seed(seed)
            log = {'seed':seed,'complete':False}
            try:
                raw,tokens = controller.generate_text(latents,sample=True,temperature=TEMPERATURE,
                    token_budget=TOKEN_CAP,chunk_tokens=TOKEN_CAP,output_schema=SCHEMA)
                graph = parse(raw)
                log.update(raw=raw,tokens=tokens.tolist(),complete=True,graph=graph.model_dump(),
                           canonical=canonical_graph_json(graph))
                graphs.append(graph)
                traces.append(GraphPolicyTrace(latents,tokens,SCHEMA,TEMPERATURE,True))
            except (GraphSampleError,ValueError,TypeError) as error:
                log.update(failure=str(error),raw=controller.last_generation.get('text'),
                    tokens=controller.last_generation.get('tokens',torch.empty(0,dtype=torch.long)).tolist())
            logs.append(log)
    return graphs,traces,logs


def actor_step(model, actor, optim, traces, cost):
    optim.zero_grad(set_to_none=True)
    reference = torch.stack([conditional_token_log_probs(model,t,reference=True).sum() for t in traces])
    current = torch.stack([conditional_token_log_probs(model,t).sum() for t in traces])
    advantage = valid_group_advantages(cost,current,reference,REFERENCE_WEIGHT)
    objective = (advantage*current).mean()
    objective.backward()
    norm = float(nn.utils.clip_grad_norm_(actor,1.,error_if_nonfinite=True))
    if norm>0:
        optim.step()
    return {'gradient_norm':norm,'loss':float(objective.detach()),'advantages':advantage.tolist(),
            'log_ratio_nats':(current.detach()-reference).tolist(),'optimizer_step':norm>0}


def decoder_step(decoder, terms, head, optim, target, cost):
    optim.zero_grad(set_to_none=True)
    redo = decoder.loss(terms,head,target)
    error = float((redo.detach()-cost).abs().max())
    if error>1e-6:
        raise ValueError('The measured pre-update decoder loss differs from the parser reward')
    redo.mean().backward()
    norm = float(nn.utils.clip_grad_norm_([head],1.,error_if_nonfinite=True))
    optim.step()
    return {'gradient_norm':norm,'reward_replay_error':error}


def score_graphs(decoder, head, targets, graphs, output, exact):
    with torch.no_grad():
        costs = iter(decoder.loss(decoder.terms(graphs),head,targets).tolist() if graphs else ())
    mean = decoder.baseline(targets)
    result = [a | {'loss':next(costs) if a['complete'] else mean,
                   'exact':a.get('canonical')==exact,'baseline':mean} for a in output]
    return result


def evaluate(model,spec,cache,decoder,heads,held):
    all_photos = []
    start = time.monotonic()
    for i,row in enumerate(held):
        target,latents = load_photo(model,spec,cache,row)
        code = canonical_graph_json(photo_graph(row))
        base = SEED+50_000+100*i
        units = {}
        for arm in ARMS:
            graphs,_,output = proposals(model,latents,base,HELD_SAMPLES,arm=='joint')
            units[arm] = score_graphs(decoder,heads[arm],target,graphs,output,code)
            # Cross the fixed proposal set against the other head to separate the changes.
            alternate = ARMS[1-ARMS.index(arm)]
            cross = score_graphs(decoder,heads[alternate],target,graphs,output,code)
            for a,b in zip(units[arm],cross,strict=True):
                a['other_decoder_loss'] = b['loss']
        all_photos.append({'name':row['name'],'family':row['family'],'graph':code,'arms':units})
        atomic_json(OUT/'held_attempts.json',all_photos)
        atomic_json(OUT/'state.json',{'stage':'held','photos':i+1,'total':len(held),
                                      'seconds_in_held':time.monotonic()-start})
    return all_photos


def summary(photos):
    pooled = {arm:[] for arm in ARMS}
    paired = []
    for photo in photos:
        for a,b in zip(photo['arms']['joint'],photo['arms']['decoder_only'],strict=True):
            if a['baseline']!=b['baseline'] or a['seed']!=b['seed']:
                raise ValueError('The matched held arms use different targets or random uniforms')
            key = {'family':photo['family'],'baseline':a['baseline'],'n':1}
            for arm,r in zip(ARMS,(a,b),strict=True):
                pooled[arm].append(key | {'fve':r['baseline']-r['loss'],'exact':r['exact'],'valid':r['complete']})
            paired.append(key | {'fve_gain':b['loss']-a['loss'],'exact_gain':int(a['exact'])-int(b['exact']),
                'policy_gain_on_joint_decoder':b['other_decoder_loss']-a['loss'],
                'policy_gain_on_control_decoder':b['loss']-a['other_decoder_loss'],
                'changed_graph':a.get('canonical')!=b.get('canonical')})
    estimates = {arm:{'attempts':len(rows),'complete':sum(r['valid'] for r in rows),
             'exact':sum(r['exact'] for r in rows),'fve':family_interval(rows,'fve','baseline',SEED,5000)}
             for arm,rows in pooled.items()}
    metrics = {k:family_interval(paired,k,'n' if k in ('exact_gain','changed_graph') else 'baseline',SEED,5000)
               for k in ('fve_gain','exact_gain','policy_gain_on_joint_decoder',
                         'policy_gain_on_control_decoder','changed_graph')}
    return estimates,metrics


def run():
    OUT.mkdir(exist_ok=False)
    start = time.monotonic()
    prior,fit,qual,held,reserve = lock_rows()
    spec = NativeFeatureContract()
    target_path = SOURCE/'qwen_native.pt'
    if image_sha256(target_path)!=prior['target_cache_sha256']:
        raise ValueError('Registered image target tensor changed')
    cache = torch.load(target_path,map_location='cpu',weights_only=True,mmap=True)
    if cache['contract']!=spec.fingerprint() or any(
            cache['sha256'][r['cache_index']]!=r['sha256'] for r in fit+qual+held+reserve):
        raise ValueError('The selected images disagree with the native feature contract or cache')
    atomic_json(OUT/'protocol.json',{'fit':fit,'qualification':qual,'held':held,
        'reserved_held_families':sorted({r['family'] for r in reserve}),'held_moving_fold':HELD_FOLD,
        'target_sha256':prior['target_cache_sha256'],'source_sha256':image_sha256(Path(__file__)),
        'prior_parser_protocol_sha256':image_sha256(FREE/'protocol.json'),'temperature':TEMPERATURE,
        'samples_per_update':GROUP,'held_draws':HELD_SAMPLES,'planned_matched_steps':UPDATES,
        'update_qualification_min_group_cost_spread':MIN_SPREAD,
        'actor_lr':ACTOR_LR,'decoder_lr':DECODER_LR,'reference_weight':REFERENCE_WEIGHT,
        'scope':'Every graph is sampled from actual pixels and a fixed two-object prompt. Use distinct seeds '
                'for TRAIN-only qualification and updates. Match decoder initialization, image order, draws, '
                'and steps. The frozen decoder ridge and its trainable residual receive canonical graph factors '
                'alone and predict the entire native feature tensor. Parser reward is pre-update MSE plus the '
                'sampled reference log ratio, without graph labels. Every invalid attempt is retained and '
                'a partially valid training group skips both optimizer paths. Held failures receive mean error.'})
    settings = json.loads(SETTINGS.read_text())
    model = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                         local_model_path=settings['local_model_path'])
    torch.manual_seed(SEED)
    attached = attach_policy_adapters(model.model.model.language_model,rank=8)
    if attached<1:
        raise ValueError('The parser has no trainable attention adapters')
    actor = [p for module in model.model.modules() if isinstance(module,PolicyLowRank)
             for p in (module.lora_a,module.lora_b)]
    initial = [p.detach().cpu().clone() for p in actor]
    decoder = TabletopDecoder(fit,cache['targets'][[r['cache_index'] for r in fit]],model.device)
    heads = {arm:nn.Parameter(torch.zeros(5,decoder.size,device=model.device)) for arm in ARMS}
    qualified = []
    qual_log = []
    for i,row in enumerate(qual):
        target,latents = load_photo(model,spec,cache,row)
        graphs,_,logs = proposals(model,latents,SEED+10_000+100*i,GROUP,False)
        with torch.no_grad():
            costs = decoder.loss(decoder.terms(graphs),heads['joint'],target).tolist() if graphs else []
        distinct = len({v.get('canonical') for v in logs if v['complete']})
        good = len(costs)==GROUP and distinct>=2 and max(costs)-min(costs)>=MIN_SPREAD
        if good:
            qualified.append(row)
        qual_log.append({'name':row['name'],'qualified':good,'distinct_graphs':distinct,
                         'mse':costs,'attempts':logs})
        atomic_json(OUT/'qualification.json',qual_log)
        atomic_json(OUT/'state.json',{'stage':'qualification','photos':i+1,'qualified':len(qualified)})
    if len(qualified)<2:
        result = {'status':'qualification_failed','qualified':len(qualified),'matched_steps':0,
                  'elapsed_seconds':time.monotonic()-start}
        atomic_json(OUT/'result.json',result)
        atomic_json(OUT/'state.json',{'stage':'complete','result':result['status']})
        return
    # First take the TRAIN-only prescreened groups. If fewer than six pass,
    # append the remaining locked schedule by its previous order.
    names = {r['name'] for r in qualified}
    schedule = (qualified+[r for r in qual if r['name'] not in names])[:UPDATES]
    actor_opt = torch.optim.AdamW(actor,lr=ACTOR_LR,weight_decay=0.,fused=True)
    dec_opts = {arm:torch.optim.AdamW([head],lr=DECODER_LR,weight_decay=0.,fused=True)
                for arm,head in heads.items()}
    learned = []
    moved = 0
    for i,row in enumerate(schedule):
        target,latents = load_photo(model,spec,cache,row)
        seed = SEED+30_000+100*i
        sets = {arm:proposals(model,latents,seed,GROUP,arm=='joint') for arm in ARMS}
        step = {'name':row['name'],'arms':{arm:s[2] for arm,s in sets.items()},'matched_step':False}
        learned.append(step)
        atomic_json(OUT/'training.json',learned)
        if i==0 and [x['tokens'] for x in sets['joint'][2]]!=[x['tokens'] for x in sets['decoder_only'][2]]:
            raise ValueError('The initial zero adapter does not reproduce frozen-parser sampled trajectories')
        if all(len(s[0])==GROUP for s in sets.values()):
            with torch.no_grad():
                terms = {arm:decoder.terms(s[0]) for arm,s in sets.items()}
                costs = {arm:decoder.loss(terms[arm],heads[arm],target) for arm in ARMS}
            step['costs'] = {a:v.tolist() for a,v in costs.items()}
            step['actor'] = actor_step(model,actor,actor_opt,sets['joint'][1],costs['joint'])
            if i==0 and max(abs(v) for v in step['actor']['log_ratio_nats'])>1e-7:
                raise ValueError('Zero-initialized actor differs from the frozen reference')
            moved += int(step['actor']['optimizer_step'])
            step['decoders'] = {a:decoder_step(decoder,terms[a],heads[a],dec_opts[a],target,costs[a]) for a in ARMS}
            step['matched_step'] = True
        atomic_json(OUT/'training.json',learned)
        atomic_json(OUT/'state.json',{'stage':'training','processed':i+1,'actor_steps':moved})
    current = [p.detach().cpu() for p in actor]
    actor_delta = max(float((a-b).abs().max()) for a,b in zip(current,initial,strict=True))
    torch.save({'actor':current,'actor_optimizer':actor_opt.state_dict(),
                'decoder':{k:p.detach().cpu() for k,p in heads.items()},
                'decoder_optimizers':{k:p.state_dict() for k,p in dec_opts.items()},
                'rng_cpu':torch.random.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),
                'contract':spec.fingerprint()},OUT/'checkpoints.pt')
    if not any(r['matched_step'] for r in learned):
        atomic_json(OUT/'result.json',{'status':'no_matched_updates','qualified':len(qualified),'matched_steps':0})
        atomic_json(OUT/'state.json',{'stage':'complete','result':'no_matched_updates'})
        return
    photos = evaluate(model,spec,cache,decoder,heads,held)
    estimates,metrics = summary(photos)
    result = {'status':'pilot_complete','qualification_passed':len(qualified),
              'matched_steps':sum(r['matched_step'] for r in learned),'nonzero_actor_optimizer_steps':moved,
              'actor_max_parameter_delta':actor_delta,'held':estimates,'paired':metrics,
              'held_family_count':len({r['family'] for r in photos}),
              'checkpoint_sha256':image_sha256(OUT/'checkpoints.pt'),'elapsed_seconds':time.monotonic()-start}
    atomic_json(OUT/'result.json',result)
    atomic_json(OUT/'state.json',{'stage':'complete','result':result['status']})


if __name__=='__main__':
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    run()

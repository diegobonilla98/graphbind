"""Matched joint optimization using actual free native graph trajectories and full reconstruction."""
from collections import defaultdict
from hashlib import sha256
import json
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.probe_controlled_native_exploration import CACHE, TOKEN_CAP, locked_rows
from experiments.probe_controlled_native_neutral_start import OUT as NEUTRAL, TEMPERATURE
from experiments.probe_controlled_native_warmstart_window import restore_parser, state_for_parser
from experiments.train_relational_residual import ARM, SETTINGS, fit_bag_means, load_examples, load_model
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import GraphSampleError
from graphbind.relational_autoencoder import load_reset_checkpoint, save_reset_checkpoint
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_optimization import make_optimizer, valid_group_advantages
from graphbind.schema import SceneGraph

OUT = OUTPUT/'controlled_native_joint'
UPDATES = 4
SAMPLES = 3
RIDGE = .1
DECODER_LR = .0003
SECONDS = 540


class FrozenGraphBasis:
    """The archived whole-graph ridge warm-start, with a trainable bank of residual targets."""
    def __init__(self, model, training):
        self.model = model
        self.device = model.controller.device
        self.embedding_cache = {}
        self.coefficients = {}
        self.means = fit_bag_means(model,training,CACHE)
        support = {canonical_graph_json(example.graph):example for example in training}
        vectors = {code:self.embedding(example.graph,code) for code,example in support.items()}
        by_bag = defaultdict(list)
        for code,example in support.items():
            by_bag[example.bag].append(vectors[code])
        self.centers = {bag:torch.stack(values).mean(0) for bag,values in by_bag.items()}
        self.new_bag_center = torch.stack(list(vectors.values())).mean(0)
        bank = torch.stack([vectors[code]-self.centers[example.bag] for code,example in support.items()]).double()
        kernel = bank@bank.T
        ridge = RIDGE*kernel.diagonal().mean().clamp_min(1e-9)
        self.projection = torch.linalg.solve(kernel+ridge*torch.eye(len(bank),device=bank.device),bank)
        counts = defaultdict(int)
        sums = {code:torch.zeros_like(model.spatial_mean) for code in support}
        for example in training:
            code = canonical_graph_json(example.graph)
            native = feature_for(example.row,CACHE,model.contract).levels.to(self.device)
            sums[code] += native.float()-self.means[example.bag]
            counts[code] += 1
        if len(set(counts.values()))!=1:
            raise ValueError('Whole-graph warm-start requires equal synthetic counts per graph code')
        self.initial = torch.stack([sums[code]/counts[code] for code in support])

    @torch.no_grad()
    def embedding(self, graph, code):
        if code not in self.embedding_cache:
            with self.model.adapter('spatial_bag'):
                values,mask,n = self.model._graph_inputs(graph,ARM,'graph')
                hidden = self.model.base.model.language_model(inputs_embeds=values,attention_mask=mask,
                    past_key_values=None,use_cache=False,return_dict=True).last_hidden_state[0,-n:]
                norm = self.model.readouts['spatial_bag'].norm(hidden.float()).flatten()
            self.embedding_cache[code] = F.normalize(norm,dim=0).cpu()
        return self.embedding_cache[code]

    @torch.no_grad()
    def graph_terms(self, graph):
        canonical = canonical_graph_json(graph)
        if canonical not in self.coefficients:
            bag = canonical_graph_json(graph,include_edges=False)
            vector = self.embedding(graph,canonical)-self.centers.get(bag,self.new_bag_center)
            coefficient = self.projection@vector.double()
            self.coefficients[canonical] = (coefficient.float().to(self.device),self.means.get(bag,self.model.spatial_mean))
        return self.coefficients[canonical]

    def losses(self, graphs, head, native):
        factors,bases = zip(*(self.graph_terms(graph) for graph in graphs),strict=True)
        prediction = (torch.stack(factors)@head.flatten(1)).reshape(len(graphs),*head.shape[1:])+torch.stack(bases)
        if prediction.shape[1:]!=native.shape:
            raise ValueError('The graph-only decoder changed the full native reconstruction target')
        return ((prediction-native).square()/self.model.spatial_variance).flatten(1).mean(1)


def sample_group(model, record, seed, size):
    traces,graphs,logs = [],[],[]
    for i in range(size):
        torch.manual_seed(seed+i)
        try:
            graph,trace = model.generate_graph(record,ARM,sample=True,temperature=TEMPERATURE,token_budget=TOKEN_CAP)
            graphs.append(graph)
            traces.append(trace)
            logs.append({'seed':seed+i,'graph':canonical_graph_json(graph),'tokens':trace.tokens.tolist()})
        except (GraphSampleError,ValueError,TypeError) as error:
            logs.append({'seed':seed+i,'failure':str(error),'prefix':model.controller.last_generation.get('text')})
    return graphs,traces,logs


def decoder_step(basis, head, optimizer, graphs, native, costs):
    optimizer.zero_grad(set_to_none=True)
    redo = basis.losses(graphs,head,native)
    difference = float((redo.detach()-costs).abs().max())
    if difference>1e-6:
        raise ValueError('Actor rewards and decoder losses differ before either decoder update')
    redo.mean().backward()
    gradient = nn.utils.clip_grad_norm_([head],1.,error_if_nonfinite=True)
    optimizer.step()
    return {'gradient_norm':float(gradient),'reward_difference':difference}


def actor_step(model, native, optimizer, traces, costs, regularizer):
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        ref = torch.stack([model.policy_log_probs(native,ARM,t,reference=True).sum() for t in traces])
    with model.adapter('spatial_parser'):
        cur = torch.stack([model.policy_log_probs(native,ARM,t).sum() for t in traces])
        advantage = valid_group_advantages(costs,cur,ref,regularizer)
        loss = (advantage*cur).mean()
        loss.backward()
        gradient = nn.utils.clip_grad_norm_(model.parameters_for(ARM,'parser'),1.,error_if_nonfinite=True)
    optimizer.step()
    return {'gradient_norm':float(gradient),'sampled_reference_log_ratio':(cur-ref).detach().tolist(),
            'advantages':advantage.tolist()}


@torch.no_grad()
def evaluate(model, basis, head, rows, seed):
    results = []
    for i,row in enumerate(rows):
        record = feature_for(row,CACHE,model.contract)
        graphs,_,attempts = sample_group(model,record,seed+i,1)
        expected = canonical_graph_json(SceneGraph.model_validate(row['graph']))
        prediction = attempts[0].get('graph')
        target = record.levels.to(model.controller.device).float()
        mean_loss = float(model.normalized_mse(model.spatial_mean,target,ARM))
        results.append({'id':row['id'],'family':row['source_group'],'complete':bool(graphs),'exact':prediction==expected,
                        'attempt':attempts[0],'mean_loss':mean_loss,
                        'error':float(basis.losses(graphs,head,target)[0]) if graphs else None})
    return results


def held_change(before, after):
    baseline = []
    accuracy = []
    for a,b in zip(before,after,strict=True):
        if a['id']!=b['id'] or a['mean_loss']!=b['mean_loss']:
            raise ValueError('Both arms must score identical images against the same TRAIN mean')
        old = a['mean_loss'] if a['error'] is None else a['error']
        new = b['mean_loss'] if b['error'] is None else b['error']
        baseline.append({'family':a['family'],'mean_loss':a['mean_loss'],'gain':old-new})
        accuracy.append({'family':a['family'],'total':1,'gain':int(b['exact'])-int(a['exact'])})
    return {'all_attempt_fve_gain':family_interval(baseline,'gain','mean_loss',SEED,10000),
            'exact_graph_gain':family_interval(accuracy,'gain','total',SEED,10000),
            'failure_rule':'A failed sample receives the TRAIN mean loss in this secondary all-attempt FVE.'}


def run(destination=OUT, confirmation=None, *, training_seed=SEED, update_count=UPDATES,
        wall_seconds=SECONDS, excluded_training_ids=()):
    destination.mkdir(exist_ok=False)
    started = time.monotonic()
    qualification = NEUTRAL/'result.json' if confirmation is None else confirmation/'result.json'
    chosen = json.loads(qualification.read_text())
    if not chosen['gate_pass']:
        result = {'status':'skipped','reason':'The role-neutral qualification did not meet its free generation gate',
                  'qualification':str(qualification)}
        atomic_json(destination/'result.json',result)
        return result
    settings = json.loads(SETTINGS.read_text())
    trained = CACHE/'manifest.json'
    splits = json.loads(trained.read_text())['splits']
    panels = locked_rows()
    held = panels['unseen_codes']
    forbidden = {r['source_group'] for r in panels['train']}
    if confirmation is not None:
        reviewed = set(json.loads((confirmation/'protocol.json').read_text())['ids'])
        forbidden.update(r['source_group'] for r in splits['train'] if r['id'] in reviewed)
    excluded = set(excluded_training_ids)
    forbidden.update(r['source_group'] for r in splits['train'] if r['id'] in excluded)
    train = sorted([r for r in splits['train'] if r['source_group'] not in forbidden],
                   key=lambda r:sha256(f'{training_seed}:matched-free-actor:{r["id"]}'.encode()).digest())
    updates = []
    for row in train:
        if not any(x['source_group']==row['source_group'] for x in updates):
            updates.append(row)
        if len(updates)==update_count:
            break
    if len(updates)!=update_count:
        raise ValueError('Too few disjoint TRAIN families for the declared matched comparison')
    atomic_json(destination/'protocol.json',{'warm_parser':str(NEUTRAL/'candidate.pt'),'held_ids':[r['id'] for r in held],
        'qualification':str(qualification),
        'warm_parser_sha256':sha256((NEUTRAL/'candidate.pt').read_bytes()).hexdigest(),
        'render_manifest_sha256':sha256(trained.read_bytes()).hexdigest(),
        'update_ids':[r['id'] for r in updates],'planned_matched_steps':update_count,'samples_per_group':SAMPLES,
        'training_seed':training_seed,'wall_seconds':wall_seconds,'excluded_training_families':sorted(forbidden),
        'scope':'Both actor arms generate unconstrained complete native graphs under the original indexed schema. '
                'Same image budget, independent random uniforms coupled by seed, both decoders fit same unmodified '
                'full native MSE, joint actor only via production sampled log-prob and reference penalty. All '
                'generated graphs are read through frozen full canonical graph states, including off-scope graphs.'})
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(settings,SOURCE/'supervised_initialization.pt')
    model.use_indexed_parser()
    load_reset_checkpoint(NEUTRAL/'candidate.pt',model,restore_rng=False)
    model.eval()
    with torch.no_grad():
        model.readouts['spatial_graph'].queries.copy_(model.readouts['spatial_bag'].queries)
        basis = FrozenGraphBasis(model,load_examples(splits['train']))
    controls = ('joint','decoder_only')
    heads = {key:nn.Parameter(basis.initial.clone()) for key in controls}
    decoders = {key:torch.optim.AdamW([head],lr=DECODER_LR,weight_decay=0.) for key,head in heads.items()}
    references = {(r['source_group'],r['variant']):SceneGraph.model_validate(r['graph']) for r in held}
    reward_check = []
    with torch.no_grad():
        for row in held:
            h = feature_for(row,CACHE,model.contract).levels.to(model.controller.device).float()
            true,foil = (references[(row['source_group'],k)] for k in (row['variant'],1-row['variant']))
            a,b = basis.losses([true,foil],basis.initial,h).tolist()
            reward_check.append({'id':row['id'],'true_mse':a,'foil_mse':b})
    atomic_json(destination/'warm_decoder_role_check.json',reward_check)
    if sum(r['true_mse']<r['foil_mse'] for r in reward_check)<3:
        raise ValueError('The whole-graph reconstruction reward is too ambiguous on the locked held pilot')
    frozen_actor = state_for_parser(model)
    optimizer = make_optimizer(model,ARM,'parser',settings['joint_learning_rate'])
    before = evaluate(model,basis,heads['joint'],held,SEED+1591)
    atomic_json(destination/'before.json',before)
    model.enable_checkpointing()
    traces = []
    for i,row in enumerate(updates):
        if time.monotonic()>started+wall_seconds-100:
            break
        record = feature_for(row,CACHE,model.contract)
        native = record.levels.to(model.controller.device).float()
        seed = training_seed+6213+i*100
        groups = {'joint':sample_group(model,record,seed,SAMPLES)}
        live_actor = state_for_parser(model)
        restore_parser(model,frozen_actor)
        groups['decoder_only'] = sample_group(model,record,seed,SAMPLES)
        restore_parser(model,live_actor)
        group = {'id':row['id'],'attempts':{key:sets[2] for key,sets in groups.items()}}
        traces.append(group)
        atomic_json(destination/'training.json',traces)
        if any(len(data[0])!=SAMPLES for data in groups.values()):
            group['matched_step'] = False
            continue
        group['matched_step'] = True
        with torch.no_grad():
            costs = {key:basis.losses(data[0],heads[key],native) for key,data in groups.items()}
        group['costs'] = {key:t.tolist() for key,t in costs.items()}
        group['actor'] = actor_step(model,record,optimizer,groups['joint'][1],costs['joint'],settings['reference_kl_weight'])
        group['decoder'] = {key:decoder_step(basis,heads[key],decoders[key],data[0],native,costs[key])
                            for key,data in groups.items()}
        atomic_json(destination/'training.json',traces)
    save_reset_checkpoint(destination/'native_joint.pt',model,{'purpose':'controlled_native_joint_match'}, {'actor':optimizer})
    torch.save({'heads':{key:v.detach().cpu() for key,v in heads.items()},'optimizer':{
        key:state.state_dict() for key,state in decoders.items()}},destination/'decoder_heads.pt')
    model.eval()
    after = {'joint':evaluate(model,basis,heads['joint'],held,SEED+1591)}
    restore_parser(model,frozen_actor)
    after['decoder_only'] = evaluate(model,basis,heads['decoder_only'],held,SEED+1591)
    result = {'status':'completed','matched_steps':sum(row.get('matched_step',False) for row in traces),
              'before':before,'after':after,'training':traces,'paired':held_change(after['decoder_only'],after['joint']),
              'seconds':time.monotonic()-started}
    atomic_json(destination/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({k:v for k,v in result.items() if k in ('status','matched_steps','reason','seconds')},indent=2))

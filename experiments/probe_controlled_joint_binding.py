"""Compare joint reconstruction training with a matched fixed policy on controlled holder swaps."""
from hashlib import sha256
import json
from math import log
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments.calibrate_relational_target import OUTPUT, SEED
from experiments.prepare_relational_compositions import DESTINATION as CONTROLLED
from experiments.probe_cell_role_decoder import (
    BASE_WIDTH, CONTRACT, DESTINATION as DECODER, ROLE_WIDTH, designs, native_batch, prediction,
)
from experiments.probe_controlled_scoped_role_readout import graph_view
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_optimization import valid_group_advantages
from graphbind.schema import SceneGraph

OUT = OUTPUT/'controlled_joint_binding'
MODEL = DECODER/'controlled_train_weights.pt'
SAMPLES, BATCH, EPOCHS = 4, 6, 2
POLICY_LR, READOUT_LR, KL_WEIGHT = .001, .001, .002


def candidate_table(splits):
    edges = {}
    for rows in splits.values():
        for row in rows:
            full = SceneGraph.model_validate(row['graph'])
            order = next(edge for edge in full.edges if edge.predicate=='left of')
            item = next(edge for edge in full.edges if edge.predicate=='holding')
            side = int(item.source==order.target)
            if side!=row['variant'] or item.source not in (order.source,order.target):
                raise ValueError('The fixed candidate order must be left then right, separately from the image')
            key = row['source_group'],side
            if key in edges:
                raise ValueError('A controlled family has repeated holder states')
            edges[key] = graph_view(row)
    return edges


def read_data():
    source = json.loads((CONTROLLED/'manifest.json').read_text())['splits']
    splits = {k:source[k] for k in ('train','unseen_codes')}
    table = candidate_table(splits)
    train,test = splits.values()
    keys = [{row['source_group'] for row in collection} for collection in (train,test)]
    hashes = [{row['provenance']['image_sha256'] for row in collection} for collection in (train,test)]
    if keys[0]&keys[1] or hashes[0]&hashes[1]:
        raise ValueError('Controlled held families must share neither groups nor images with warmup or joint fitting')
    rows = train+test
    candidates = [tuple(table[row['source_group'],side] for side in (0,1)) for row in rows]
    codes = [[canonical_graph_json(graph) for graph in pair] for pair in candidates]
    if any(a==b for a,b in codes):
        raise ValueError('A held-instance role swap must change the strict canonical graph')
    graph_fields = torch.stack([designs([p[side].model_dump() for p in candidates]) for side in (0,1)],dim=1)
    if (graph_fields[:,0,:,:BASE_WIDTH+ROLE_WIDTH]-graph_fields[:,1,:,:BASE_WIDTH+ROLE_WIDTH]).abs().max()>2e-6:
        raise ValueError('The alternative holding edge changed location, inventory or blind inputs')
    targets = torch.stack([feature_for(row,CONTROLLED,CONTRACT).levels for row in rows])
    return rows,len(train),codes,graph_fields,targets


def pooled_policy_input(native, norm):
    mean,scale = norm
    outputs = []
    for batch in torch.arange(len(native)).split(BATCH):
        x = (native[batch].to('cuda',dtype=torch.float32)-mean)/scale
        x = x.transpose(2,3).reshape(len(batch),len(CONTRACT.levels)*CONTRACT.channels,12,12)
        outputs.append(F.normalize(F.avg_pool2d(x,3).flatten(1),dim=1))
    return torch.cat(outputs)


def candidate_mse(role, base, field, native, batch, norm):
    target = native_batch(native,batch,norm).view(len(batch),CONTRACT.tokens,-1)
    flat = field[batch].flatten(0,2)
    reconstructed = prediction(flat,{'bound':role},base,'bound').reshape(len(batch),2,CONTRACT.tokens,-1)
    if reconstructed.shape[2:]!=target.shape[1:]:
        raise ValueError('Both candidate graphs must reconstruct the original full native tensor')
    return (reconstructed-target[:,None]).square().mean((2,3)),target.square().mean((1,2))


def evaluate(actor, role, base, field, native, inputs, index, norm, rows):
    records = []
    with torch.no_grad():
        for batch in index.split(BATCH):
            losses,denominator = candidate_mse(role,base,field,native,batch,norm)
            prob = actor(inputs[batch]).flatten().sigmoid()
            chosen = prob>=.5
            for i,k in enumerate(batch.tolist()):
                correct = rows[k]['variant']
                p = float(prob[i]); a,b = losses[i].tolist()
                oracle,foil = (a,b) if correct==0 else (b,a)
                records.append({'family':rows[k]['source_group'],'id':rows[k]['id'],'total':1,'true_action':correct,
                                'probability_right':p,'expected_correct':p if correct else 1-p,
                                'greedy_correct':.5 if p==.5 else float(bool(chosen[i])==bool(correct)),
                                'oracle_error':oracle,'foil_error':foil,'oracle_margin':foil-oracle,
                                'expected_error':(1-p)*a+p*b,'baseline':float(denominator[i])})
    den = sum(row['baseline'] for row in records)
    return {'expected_accuracy':family_interval(records,'expected_correct','total',SEED,10000),
            'greedy_accuracy':family_interval(records,'greedy_correct','total',SEED,10000),
            'expected_fve':1-sum(r['expected_error'] for r in records)/den,
            'oracle_fve':1-sum(r['oracle_error'] for r in records)/den,'records':records}


def update(actor, role, base, field, native, inputs, batch, uniform, norm, decoder_optim, actor_optim=None):
    logits = actor(inputs[batch]).flatten()
    actions = (uniform<logits.detach().sigmoid()[:,None]).long()
    logs = F.logsigmoid(logits[:,None]*(actions*2-1))
    losses,_ = candidate_mse(role,base,field,native,batch,norm)
    observed = losses.gather(1,actions)
    if actor_optim is not None:
        reference = torch.full_like(logs,-log(2))
        weights = torch.stack([valid_group_advantages(row,cur,ref,KL_WEIGHT)
                               for row,cur,ref in zip(observed,logs,reference,strict=True)])
        if weights.sum(1).abs().max()>2e-6:
            raise ValueError('Independent-group baseline failed to cancel the conditional normalizer')
        actor_optim.zero_grad(set_to_none=True)
        (weights*logs).mean().backward()
        actor_grad = float(nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True))
        actor_optim.step()
    else:
        actor_grad = 0.
    decoder_optim.zero_grad(set_to_none=True)
    observed.mean().backward()
    decoder_grad = float(nn.utils.clip_grad_norm_([role],1.,error_if_nonfinite=True))
    decoder_optim.step()
    return {'actor_gradient':actor_grad,'decoder_gradient':decoder_grad,'actions':actions.tolist(),
            'preupdate_candidate_losses':losses.detach().tolist(),'preupdate_sample_loss':float(observed.detach().mean()),
            'mixed_action_images':int((actions.min(1).values!=actions.max(1).values).sum())}


def contrasts(joint, frozen):
    rows = []
    for a,b in zip(joint['records'],frozen['records'],strict=True):
        if a['id']!=b['id'] or a['baseline']!=b['baseline']:
            raise ValueError('Comparison is not scoring identical held images against the same mean')
        rows.append({'family':a['family'],'den':a['baseline'],'total':1.,
                     'fve_gain':b['expected_error']-a['expected_error'],
                     'accuracy_gain':a['expected_correct']-b['expected_correct']})
    return {'fve_gain':family_interval(rows,'fve_gain','den',SEED,10000),
            'accuracy_gain':family_interval(rows,'accuracy_gain','total',SEED,10000)}


def run():
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    rows,n,codes,fields,native = read_data()
    fields = fields.to('cuda')
    warm = torch.load(MODEL,map_location='cuda',weights_only=True)
    if warm['native_contract']!=CONTRACT.fingerprint():
        raise ValueError('The frozen warm decoder in this control uses a different activation contract')
    orig = json.loads((DECODER/'controlled_train_split.json').read_text())['training_ids']
    if set(orig)!={row['id'] for row in rows[:n]}:
        raise ValueError('The original decoder must use the declared TRAIN renders only')
    arms = ('joint','decoder_only')
    base,norm = warm['base'],warm['norm']
    inputs = pooled_policy_input(native,norm)
    held = torch.arange(n,len(rows))
    actors = {key:nn.Linear(inputs.size(1),1,device='cuda') for key in arms}
    for actor in actors.values():
        nn.init.zeros_(actor.weight); nn.init.zeros_(actor.bias)
    roles = {key:nn.Parameter(warm['weights']['bound'].clone()) for key in arms}
    actor_optim = torch.optim.AdamW(actors['joint'].parameters(),lr=POLICY_LR,weight_decay=0.)
    dec_optim = {key:torch.optim.AdamW([role],lr=READOUT_LR,weight_decay=0.) for key,role in roles.items()}
    protocol = {'candidate_graphs_by_id':{row['id']:graphs for row,graphs in zip(rows,codes,strict=True)},
                'train_ids':orig,'held_ids':[row['id'] for row in rows[n:]],'contract':CONTRACT.fingerprint(),
                'warm_decoder_sha256':sha256(MODEL.read_bytes()).hexdigest(),'seed':SEED,'samples':SAMPLES,
                'batch':BATCH,'epochs':EPOCHS,'policy_lr':POLICY_LR,'readout_lr':READOUT_LR,'kl':KL_WEIGHT,
                'scope':'The parser has two supplied complete canonical candidates with the holding source as the only '
                        'difference. It sees the exact native activation through fixed average pooling. The joint '
                        'stage uses only decoder MSE reward and a uniform policy reference. Decoder-only keeps the '
                        'uniform policy frozen. The warm decoder was fitted on supplied TRAIN graphs. Each arm sees '
                        'the same images and draws from the same uniform random numbers.'}
    atomic_json(OUT/'protocol.json',protocol)
    start = evaluate(actors['joint'],roles['joint'],base,fields,native,inputs,held,norm,rows)
    if sum(r['oracle_margin']>0 for r in start['records'])<.9*len(held):
        raise ValueError('The warm reconstruction reward lacks the declared controlled endpoint discrimination')
    atomic_json(OUT/'before.json',start)
    generator = torch.Generator().manual_seed(SEED)
    trace = []
    for epoch in range(EPOCHS):
        for batch in torch.randperm(n,generator=generator).split(BATCH):
            uniform = torch.rand((len(batch),SAMPLES),generator=generator).to('cuda')
            updates = {}
            for key in arms:
                updates[key] = update(actors[key],roles[key],base,fields,native,inputs,batch,uniform,norm,
                                      dec_optim[key],actor_optim if key=='joint' else None)
            trace.append({'epoch':epoch,'ids':[rows[i]['id'] for i in batch.tolist()],'updates':updates})
        atomic_json(OUT/'training.json',trace)
    if any(torch.count_nonzero(p) for p in actors['decoder_only'].parameters()):
        raise ValueError('The matched decoder-only graph policy changed')
    if not any(step['updates']['joint']['actor_gradient']>0 for step in trace):
        raise ValueError('Joint reconstruction never generated an actor gradient')
    scores = {key:evaluate(actors[key],roles[key],base,fields,native,inputs,held,norm,rows) for key in arms}
    summary = {'before':start,'after':scores,'paired':contrasts(scores['joint'],scores['decoder_only']),
               'steps_per_arm':len(trace),'seconds':time.monotonic()-started}
    atomic_json(OUT/'result.json',summary)
    torch.save({'actor':actors['joint'].state_dict(),'actor_optim':actor_optim.state_dict(),'roles':roles,
                'decoder_optim':{key:opt.state_dict() for key,opt in dec_optim.items()},'rng':generator.get_state()},
               OUT/'joint_checkpoint.pt')
    return summary


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps(result['paired'],indent=2))

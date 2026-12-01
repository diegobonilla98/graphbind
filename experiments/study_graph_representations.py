"""Measure descriptive reconstruction and semantic retention in frozen visual representations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from experiments.train_nla_spatial_joint import CACHE, MODEL_CONFIG, ROOT, feature_for, read
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.nla_graph import NativeGraphNLA
from graphbind.relational_features import NativeFeatureContract, configure_reset_prompt

BASE = ROOT/'runs/nla_spatial_joint_20261130'
SCENE = 'Consider this visual scene and form a general representation of what is visible.'
GRAPH = 'The following is a human-readable graph of a visual scene.'
LAYERS = (8,18,30)


def dataset():
    reg=read(BASE/'selection.json')
    train={r['id']:r for r in reg['train']}
    messages={}
    for line in (BASE/'samples.jsonl').read_text().splitlines():
        for r in json.loads(line)['reference']:
            if r['message'] and r['id'] in train:
                messages.setdefault(r['id'],r['message'])
    order=lambda x:hashlib.sha256(f'representation:{x}'.encode()).digest()
    keys=sorted(messages,key=order)[:240]
    a=[train[k] for k in keys]
    validation=read(BASE/'validation-002048.json')['examples']
    assert [r['id'] for r in reg['val']]==[r['id'] for r in validation]
    return a,reg['val'],[messages[k] for k in keys],[r['student']['message'] for r in validation]


def controller(device,contract):
    settings=read(MODEL_CONFIG)
    m=LatentGraphLM(contract.model_id,contract.revision,device=device,
        local_model_path=settings['local_model_path'],max_pixels=contract.image_side**2)
    configure_reset_prompt(m)
    return m


def layer_vectors(lm, call, length):
    """Residual after exactly L blocks, before terminal normalization."""
    values={}
    model=lm.model.model.language_model
    def capture(layer):
        def hook(_,args,out):
            dev=out.device
            ends=length.to(dev)
            at=ends[:,None]+torch.arange(-4,0,device=dev)
            values[layer]=out[torch.arange(len(ends),device=dev)[:,None],at].detach().cpu()
        return hook
    hooks=[model.layers[k-1].register_forward_hook(capture(k)) for k in LAYERS]
    try:
        call()
    finally:
        for h in hooks:h.remove()
    return values


def image_vectors(lm,parser,records):
    inputs=[lm.retask(r.latents,SCENE) for r in records]
    mixed, data=parser.pack(inputs)
    def forward():
        with lm.cached_vision(mixed):
            lm.model.model(**data,pixel_values=torch.zeros(1,device=lm.device),use_cache=False)
        if lm.last_vision_cache_calls!=1:
            raise RuntimeError('Expected exactly one registered vision package')
    return layer_vectors(lm,forward,data['attention_mask'].sum(1))


def graph_tokens(lm,graph):
    messages=[{'role':'user','content':f'{GRAPH}\n{graph}\n\n{SCENE}'}]
    text=lm.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    return torch.tensor(lm.processor.tokenizer.encode(text,add_special_tokens=False))


def text_vectors(lm,messages):
    ids=[graph_tokens(lm,m or '{"n":[],"e":[]}') for m in messages]
    x=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True,
              padding_value=lm.processor.tokenizer.pad_token_id).to(lm.device)
    length=torch.tensor([len(i) for i in ids],device=lm.device)
    mask=(torch.arange(x.shape[1],device=lm.device)[None,:]<length[:,None]).long()
    return layer_vectors(lm,lambda:lm.model.model.language_model(input_ids=x,attention_mask=mask,
                         use_cache=False),length)


@torch.inference_mode()
def extract(out,device):
    out.mkdir(exist_ok=True,parents=True)
    train,held,codes_a,codes_b=dataset()
    rows=train+held
    messages=codes_a+codes_b
    contract=NativeFeatureContract()
    lm=controller(device,contract)
    parser=NativeGraphNLA(lm)
    views={k:[] for k in ('spatial','pooled',*LAYERS)}
    texts={k:[] for k in LAYERS}
    for i in range(0,len(rows),8):
        records=[feature_for(r,CACHE,contract) for r in rows[i:i+8]]
        fields=torch.stack([r.levels[0] for r in records])
        views['spatial'].append(fields)
        views['pooled'].append(fields.float().mean(1,keepdim=True))
        for k,x in image_vectors(lm,parser,records).items():views[k].append(x)
        for k,x in text_vectors(lm,messages[i:i+8]).items():texts[k].append(x)
        if not i%32:print('representations extracted',min(i+8,len(rows)),'/',len(rows),flush=True)
    package={'views':{str(k):torch.cat(x) for k,x in views.items()},'texts':{str(k):torch.cat(x) for k,x in texts.items()},
             'rows':rows,'messages':messages,'n_train':len(train),'contract':contract.fingerprint(),'prompt':SCENE,'layers':LAYERS}
    temp=out/'paired.tmp'
    torch.save(package,temp)
    temp.replace(out/'paired.pt')


def design(features, train, held, penalty):
    x=features.float()
    m=x[train].mean(0)
    a=x[train]-m
    gram=a@a.T
    gram.diagonal().add_(penalty*gram.diagonal().mean().clamp_min(1e-8))
    return torch.linalg.solve(gram,a@(x[held]-m).T).T


def reconstruction(text,target,n,valid):
    y=target.float()
    x=text.float()
    indices=torch.arange(n)
    hold=torch.arange(n,len(y))
    # Report the same graph embeddings, ridge grid, folds, and missing-message rule for every target.
    def score(train,test,lam):
        mu=y[train].mean(0)
        estimate=mu+(design(x,train,test,lam)@(y[train]-mu))*valid[test,None]
        err=(y[test]-estimate).square().sum(1)
        norm=(y[test]-mu).square().sum(1)
        return err,norm,estimate
    options={}
    for lam in (.03,.3,3.,30.):
        f=[score(indices[indices%4!=k],indices[indices%4==k],lam) for k in range(4)]
        options[lam]=1-float(sum(e.sum() for e,_,_ in f)/sum(b.sum() for _,b,_ in f))
    lam=max(options,key=options.get)
    error,base,decoded=score(indices,hold,lam)
    return {'fve':1-float(error.sum()/base.sum()),'cv_fve':options,'penalty':lam,
            'squared_error':error.tolist(),'mean_baseline_error':base.tolist()},decoded


def label_sets(graph):
    nodes={n['id']:n for n in graph['nodes']}
    present=[e for e in graph['edges'] if e.get('status','present')=='present']
    counts=Counter(n['label'] for n in nodes.values())
    return {'object':set(counts),'multiplicity':{k for k,n in counts.items() if n>=2},
        'attribute_word':{a for n in nodes.values() for a in n['attributes']},
        'attribute':{(n['label'],a) for n in nodes.values() for a in n['attributes']},
        'predicate':{e['predicate'] for e in present},
        'relation':{(nodes[e['source']]['label'],e['predicate'],nodes[e['target']]['label']) for e in present},
        'spatial':{(n['label'],int(3*(n['box'][0]+n['box'][2])/2),int(3*(n['box'][1]+n['box'][3])/2))
                   for n in nodes.values() if n.get('box')}}


def retention_labels(rows,n):
    ids={r['id'] for r in rows}
    reg={}
    for split in ('train','val'):
        with (ROOT/f'data/pretraining/external_v1/{split}.jsonl').open() as f:
            for line in f:
                r=json.loads(line)
                if r['id'] in ids:reg[r['id']]=label_sets(r['graph'])
    labs=[reg[r['id']] for r in rows]
    return {k:[z[k] for z in labs] for k in labs[0]}


def retention(x,labels,n):
    x=x.float().flatten(1)
    w=design(x,torch.arange(n),torch.arange(n,len(x)),1.)
    # Rank recorded positives among held scenes. Partial labels make AP conservative.
    result={}
    for kind,sets in labels.items():
        labels=[v for v,count in Counter(z for row in sets[:n] for z in row).items() if count>=5]
        truth=torch.tensor([[v in row for v in labels] for row in sets],dtype=torch.float32)
        positive=truth[n:].sum(0)
        mask=(positive>=2)&(positive<len(x)-n)
        if not mask.any():
            result[kind]={'classes':0}
            continue
        scores=w@truth[:n,mask]
        held=truth[n:,mask]
        ordered=held.gather(0,scores.argsort(dim=0,descending=True))
        ap=((ordered.cumsum(0)/torch.arange(1,len(held)+1)[:,None])*ordered).sum(0)/ordered.sum(0)
        result[kind]={'classes':int(mask.sum()),'macro_ap':float(ap.mean()),'chance_prevalence':float(held.mean())}
    return result


def affine_identity(text,target,n,valid):
    x,y=text.float(),target.float()
    # Same residual basis and token positions. Center/scale are fitted on train only.
    a,b=x[:n]-x[:n].mean(0),y[:n]-y[:n].mean(0)
    scale=float((a*b).sum()/a.square().sum().clamp_min(1e-8))
    residual=y[n:]-y[:n].mean(0)
    estimate=(x[n:]-x[:n].mean(0))*scale*valid[n:,None]
    fixed=(x[n:]-y[:n].mean(0))*valid[n:,None]
    return {'scale':scale,'fve':float(1-(residual-estimate).square().sum()/residual.square().sum()),
            'raw_identity_fve':float(1-(residual-fixed).square().sum()/residual.square().sum())}


def analyze(out):
    torch.set_num_threads(6)
    d=torch.load(out/'paired.pt',weights_only=True,map_location='cpu',mmap=True)
    n=d['n_train']
    ok=torch.tensor([m is not None for m in d['messages']])
    common=d['texts'][str(LAYERS[-1])][:,-1]
    labels=retention_labels(d['rows'],n)
    data={}
    for layer,v in d['views'].items():
        variants=((layer,v),) if layer in ('spatial','pooled') else ((f'layer_{layer}',v[:,-1:]),(f'layer_{layer}_four',v))
        for name,field in variants:
            y=field.flatten(1)
            fit,reconstruction_held=reconstruction(common,y,n,ok)
            result={'shape':list(field.shape[1:]),'reconstruction':fit,
                    'semantic':retention(field,labels,n),
                    'semantic_after_reconstruction':retention(torch.cat((y[:n],reconstruction_held)),labels,n)}
            if layer in d['texts']:
                x=d['texts'][layer][:,-field.shape[1]:].flatten(1)
                result['same_layer_readout']=reconstruction(x,y,n,ok)[0]
                result['pretrained_basis']=affine_identity(x,y,n,ok)
            data[name]=result
            print(name,result['reconstruction']['fve'],{k:v.get('macro_ap') for k,v in result['semantic'].items()},flush=True)
    atomic_json(out/'summary.json',{'train':n,'held':len(ok)-n,'valid_held':int(ok[n:].sum()),
            'method':'Matched archived graphs, common frozen text features and training-only ridge selection. Semantic probes use the same frozen features and recorded positives only.',
            'targets':data})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--device',default='cuda')
    p.add_argument('--analyze-only',action='store_true')
    a=p.parse_args()
    if not a.analyze_only:extract(a.out,a.device)
    analyze(a.out)

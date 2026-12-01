"""Diagnostic transfer of v26's pretrained 144 learned spatial queries."""
import argparse
import json
from pathlib import Path
import shutil
import time

import torch

from experiments.probe_nla_spatial import archived, read, summarize, variant
from experiments.train_nla_natural import CACHE, ROOT
from experiments.train_relational_residual import load_model
from graphbind.image_data import atomic_json, image_sha256
from graphbind.nla_graph import parse_message
from graphbind.relational_evaluation import feature_for


@torch.no_grad()
def decode(model, messages, scope, *, serialized=False):
    keys = list(dict.fromkeys(m for m in messages if m is not None))
    output = {}
    for begin in range(0,len(keys),12):
        batch = keys[begin:begin+12]
        if serialized:
            rows = [model._serialized_graph_inputs(code,'spatial',scope)[0][0] for code in batch]
        else:
            rows = [model._graph_inputs(parse_message(code),'spatial',scope)[0][0] for code in batch]
        inputs = torch.nn.utils.rnn.pad_sequence(rows,batch_first=True)
        length = torch.tensor([len(row) for row in rows],device=inputs.device)
        positions = torch.arange(inputs.shape[1],device=inputs.device)
        mask = (positions[None]<length[:,None]).long()
        with model.adapter(f'spatial_{scope}'):
            hidden = model.base.model.language_model(inputs_embeds=inputs,attention_mask=mask,
                                                      use_cache=False,return_dict=True).last_hidden_state
        spatial = length[:,None]-144+torch.arange(144,device=inputs.device)[None]
        hidden = hidden[torch.arange(len(inputs),device=inputs.device)[:,None],spatial]
        head = model.readouts[f'spatial_{scope}']
        result = head.projection(head.norm(hidden.float()))[:,:,:2560]
        mean = model.spatial_mean[0]
        output.update(zip(batch,(result+mean-mean.mean(0,keepdim=True)).cpu(),strict=True))
    print(f'{scope}: {len(output)} pretrained spatial predictions',flush=True)
    return output


def scale_train(guesses, target, mean):
    valid = torch.tensor([v is not None for v in guesses])
    response = target[valid]-mean
    delta = torch.stack([v-mean for v in guesses if v is not None])
    dot = float((response*delta).sum(dtype=torch.float64))
    energy = float(delta.square().sum(dtype=torch.float64))
    return min(max(dot / max(energy,1e-12),0.),1.)


@torch.no_grad()
def run(source, positional_run, out):
    started = time.monotonic()
    torch.set_num_threads(4)
    out.mkdir(exist_ok=False)
    shutil.copy(__file__,out/'source.py')
    selection = read(source/'selection.json')
    previous = read(positional_run/'protocol.json')
    assert image_sha256(source/'selection.json') == previous['source_hashes']['selection.json']
    panel = previous['review']
    warm = archived(source,'warm',selection['warm'],1)
    held = {name:archived(source,f'held_{name}',selection['held'],2) for name in ('reference','joint')}
    settings = read(ROOT/'configs/relational_reset.json')
    pretrained = CACHE/'supervised_initialization.pt'
    atomic_json(out/'protocol.json',{'settings':settings,'pretrained_sha256':image_sha256(pretrained),
        'same_saved_outputs_from':str(source),'review_protocol_sha256':image_sha256(positional_run/'protocol.json'),
        'scope':'v26 pretrained queries, adapters and readouts trained on external TRAIN source graphs. '
                'The final-level slice is compared to the identical archived target. A single nonnegative '
                'amplitude per arm is fitted to saved warm graph pairs. No updates to the learned queries.'})
    model = load_model(settings,pretrained)
    spec = model.contract
    targets = {kind:torch.stack([feature_for(row,CACHE,spec).levels[0].float() for row in selection[kind]])
               for kind in ('warm','held')}
    checkpoint = torch.load(source/'initial.pt',map_location='cpu',mmap=True,weights_only=True)
    mean = checkpoint['target_mean'].reshape(144,-1)
    torch.testing.assert_close(targets['warm'].mean(0),mean,atol=2e-6,rtol=2e-6)
    rows = [row for cohort in held.values() for row in cohort]
    graph = decode(model,[variant(r,'graph') for r in warm+rows]+[variant(r,'reverse') for r in rows]+
                   [r['edited'] for r in panel],'graph')
    bag = decode(model,[variant(r,'bag') for r in warm+rows],'bag')
    gain = {scope:scale_train([d.get(variant(r,scope)) for r in warm],targets['warm'],mean)
            for scope,d in (('graph',graph),('bag',bag))}
    torch.save({'source_checkpoint':str(pretrained),'train_mean':mean,'scales':gain},out/'calibration.pt')
    normalizer = checkpoint['target_scale']**2

    def errors(messages, truth, scope):
        values = graph if scope == 'graph' else bag
        output = torch.stack([mean+gain[scope]*(values[m]-mean) if m is not None else mean for m in messages])
        return ((output-truth).square().sum((1,2),dtype=torch.float64)/normalizer).tolist()

    results = {}
    y = targets['held'].repeat_interleave(2,dim=0)
    base = ((y-mean).square().sum((1,2),dtype=torch.float64)/normalizer).tolist()
    for name,draws in held.items():
        valid = [r['message'] for r in draws]
        reverse = [variant(r,'reverse') for r in draws]
        stats = {'graph':errors(valid,y,'graph'),'bag':errors([variant(r,'bag') for r in draws],y,'bag'),
                 'reversed':errors(reverse,y,'graph'),'image_shuffle':errors(valid[-2:]+valid[:-2],y,'graph')}
        records = [{'family':r['family'],'id':r['id'],'valid':valid[i] is not None,'changed':valid[i]!=reverse[i],
                    'base':base[i]} | {key:values[i] for key,values in stats.items()} for i,r in enumerate(draws)]
        results[name]=summarize(records)
        atomic_json(out/f'{name}_errors.json',records)
    truth = targets['held'][[r['index'] for r in panel]]
    stats = {'graph':errors([r['primary'] for r in panel],truth,'graph'),
             'foil':errors([r['edited'] for r in panel],truth,'graph'),
             'bag':errors([r['bag'] for r in panel],truth,'bag')}
    records = [{'family':r['family'],'id':r['id'],'valid':True,'changed':True,'base':base[2*r['index']]} |
               {key:values[i] for key,values in stats.items()} for i,r in enumerate(panel)]
    results['verified'] = summarize(records)
    results['verified_groups'] = {name:summarize([r for r,c in zip(records,panel,strict=True)
                                                 if c['kind'].startswith(name)])
                                  for name in ('direction','object','same-category')}
    atomic_json(out/'verified_errors.json',records)
    atomic_json(out/'summary.json',results | {'scales':gain,'elapsed_seconds':time.monotonic()-started})
    print(json.dumps(results,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('source','positional_run','output'):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    run(args.source,args.positional_run,args.output)

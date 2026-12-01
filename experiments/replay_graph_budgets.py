"""Re-score the same rich checkpoint across greedy generation budgets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from experiments.train_nla_spatial_joint import CACHE, CALIBRATION, SOURCE, attempt_row, read
from experiments.study_graph_representations import controller
from graphbind.image_data import atomic_json, image_sha256
from graphbind.nla_graph import NativeGraphNLA
from graphbind.nla_native_decoder import DECODER_BANKS, NativeSpatialDecoder
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract


@torch.inference_mode()
def run(path, step, out):
    out.mkdir(exist_ok=False,parents=True)
    file=path/f'step-{step:06}.pt'
    data=torch.load(file,weights_only=True,map_location='cpu',mmap=True)
    settings=data['identity']['<settings>']['settings']
    old=read(path/f'validation-{step:06}.json')['examples']
    contract=NativeFeatureContract()
    lm=controller('cuda',contract)
    parser=NativeGraphNLA(lm,rank=settings['rank'],wire=settings['wire'],decoder_banks=DECODER_BANKS)
    source=torch.load(SOURCE,weights_only=True,map_location='cpu',mmap=True)
    cal=torch.load(CALIBRATION,weights_only=True,map_location='cpu')
    stats=torch.load(path/'train_stats.pt',weights_only=True,map_location='cpu')
    ar=NativeSpatialDecoder(parser,contract,source['learned'],cal,stats['mean'],settings['decoder_cross_width'])
    ar.restore(data['decoder'])
    for p,x in zip(parser.parameters(),data['actor'],strict=True):p.copy_(x)
    val=read(path/'selection.json')['val']
    assert [r['id'] for r in val]==[r['id'] for r in old]
    rows={256:[],384:[],512:[]}
    for st in range(0,len(val),settings['validation_batch']):
        selected=val[st:st+settings['validation_batch']]
        records=[feature_for(r,CACHE,contract) for r in selected]
        visual=[parser.latents(r) for r in records]
        y=torch.stack([r.levels[0].float() for r in records]).to(lm.device)
        generated=parser.sample(visual,512,settings['temperature'],greedy=True)
        for cap in rows:
            attempts=[]
            for j,(r,a) in enumerate(zip(selected,generated,strict=True)):
                prior=old[st+j]['student']
                if cap==256:
                    item=prior.copy()
                    item['normalized_error']=prior['losses']['spatial_joint']
                    item['base']=old[st+j]['base']
                    item['prefix_matches']=a.tokens[:256].tolist()==prior['sample_tokens']
                else:
                    item=attempt_row(a,r,parser)
                    if len(a.tokens)>cap:
                        item.update(message=None,failure='token cap',graph=None,
                                    raw=lm.processor.tokenizer.decode(a.tokens[:cap],skip_special_tokens=True),
                                    sample_tokens=a.tokens[:cap].tolist())
                attempts.append(item)
            if cap!=256:
                msgs=[ar.tokens_for(a['message']) if a['message'] else None for a in attempts]
                errors=ar.costs(msgs,y,'spatial_joint',stats['variance'])
                for item,err,r in zip(attempts,errors.tolist(),old[st:st+len(selected)],strict=True):
                    item['normalized_error']=err;item['base']=r['base']
            rows[cap]+=attempts
        atomic_json(out/'attempts.json',rows)
        print('checked budget for',st+len(selected),'/',len(val),flush=True)
    summary={}
    for cap,seq in rows.items():
        valid=[x for x in seq if x['message']]
        repeated=[len(lines)-len(set(lines)) for r in seq if (lines:=r['raw'].splitlines())]
        summary[cap]={'valid':len(valid), 'token_cap':sum(x['failure']=='token cap' for x in seq),
             'errors':dict(Counter((x['failure'] or 'valid').splitlines()[0] for x in seq)),
             'mean_tokens':sum(len(x['sample_tokens']) for x in seq)/len(seq),
             'repeated_lines':sum(repeated),
             'mean_entities':sum(len(json.loads(x['message'])['n']) for x in valid)/max(1,len(valid)),
             'mean_edges':sum(len(json.loads(x['message'])['e']) for x in valid)/max(1,len(valid)),
             'fve':1-sum(x['normalized_error'] for x in seq)/sum(x['base'] for x in seq)}
    atomic_json(out/'summary.json',{'checkpoint':str(file),'sha256':image_sha256(file),'rows':summary,
               'same_256_prefixes':sum(x['prefix_matches'] for x in rows[256]),'families':len(val)})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path);p.add_argument('step',type=int);p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))

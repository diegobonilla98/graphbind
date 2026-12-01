"""Check the stronger shared patch map against matched relation controls."""
import json
import shutil
from pathlib import Path
import sys

import torch

from experiments.probe_nla_spatial import archived, fit, read, summarize, variant
from experiments.train_nla_natural import CACHE
from graphbind.image_data import atomic_json
from graphbind.nla_spatial import SpatialRidge, pack_field, query_features
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract


@torch.no_grad()
def run(source, saved, out):
    torch.set_num_threads(12)
    out.mkdir(exist_ok=False)
    shutil.copy(__file__,out/'source.py')
    kind = 'global_spatial_head'
    checkpoint = torch.load(saved/'readout.pt',map_location='cpu',mmap=True,weights_only=True)
    model = SpatialRidge(**checkpoint['models'][kind])
    states = torch.load(saved/'message_states.pt',map_location='cpu',mmap=True,weights_only=True)
    selection = read(source/'selection.json')
    spec = NativeFeatureContract()
    warmed_targets = pack_field(torch.stack([feature_for(r,CACHE,spec).levels[0].float() for r in selection['warm']]))
    previous = torch.load(source/'initial.pt',map_location='cpu',mmap=True,weights_only=True)
    scale = previous['target_scale']**2

    def features(messages):
        empty = torch.zeros_like(next(iter(states.values())))
        mask = torch.tensor([m is not None for m in messages])
        matrix = torch.stack([states[m] if m is not None else empty for m in messages])
        return query_features(matrix,False),mask

    warm = archived(source,'warm',selection['warm'],1)
    x, valid = features([variant(row,'bag') for row in warm])
    center = warmed_targets.mean(0)
    model_bag, calibration = fit(x,warmed_targets,valid)
    atomic_json(out/'calibration.json',calibration)
    torch.save(model_bag.state_dict(),out/'bag_readout.pt')

    def errors(decoder, messages, y):
        vectors,mask = features(messages)
        predictions = torch.where(mask[:,None,None],decoder.predict_tiles(vectors),center)
        return ((predictions-y).square().sum((1,2),dtype=torch.float64)/scale).tolist()

    panel = read(saved/'protocol.json')['review']
    y = pack_field(torch.stack([feature_for(r,CACHE,spec).levels[0].float() for r in selection['held']]))
    result = {}
    for scope in ('reference','joint','verified'):
        if scope == 'verified':
            records = [dict(r) for r in read(saved/'verified_errors.json')]
            messages = [r['primary'] for r in panel]
            bag = [r['bag'] for r in panel]
            foil = [r['edited'] for r in panel]
            target = y[[r['index'] for r in panel]]
            foil_key = 'foil'
        else:
            records = [dict(r) for r in read(saved/f'{scope}_errors.json')]
            attempts = archived(source,f'held_{scope}',selection['held'],2)
            messages = [variant(r,'graph') for r in attempts]
            bag = [variant(r,'bag') for r in attempts]
            foil = [variant(r,'reverse') for r in attempts]
            target = y.repeat_interleave(2,dim=0)
            foil_key = 'reversed'
        stats = {'graph':errors(model,messages,target),'bag':errors(model_bag,bag,target),
                 foil_key:errors(model,foil,target)}
        if scope != 'verified':
            stats['image_shuffle'] = errors(model,messages[-2:]+messages[:-2],target)
        compact = []
        for i,r in enumerate(records):
            assert abs(r[kind]-stats['graph'][i]) < 5e-6
            compact.append({k:r[k] for k in ('id','family','valid','changed','base')} |
                           {k:v[i] for k,v in stats.items()})
        result[scope] = summarize(compact)
        atomic_json(out/f'{scope}_errors.json',compact)
    atomic_json(out/'summary.json',result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    run(*(Path(path) for path in sys.argv[1:]))

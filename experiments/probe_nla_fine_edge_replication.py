"""Test a frozen fine-detail edge correction on additional reviewed photo families."""
import argparse
from itertools import chain
from pathlib import Path
import shutil
import time

import torch

from experiments.probe_nla_same_decoder import cases_for
from experiments.probe_nla_spatial import archived, read, verified_panel
from experiments.probe_nla_spatial_bands import BANDS, calculate, held_result
from experiments.probe_nla_spatial_transfer import decode
from experiments.train_nla_natural import CACHE, ROOT
from experiments.train_relational_residual import load_model
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_evaluation import feature_for


@torch.no_grad()
def run(source, transfer, prior_panel, bands_run, review, out):
    started = time.monotonic()
    out.mkdir(exist_ok=False)
    torch.set_num_threads(6)
    shutil.copy2(__file__,out/'source.py')
    shutil.copy2(review,out/'review.json')
    received = read(bands_run/'protocol.json')
    for name,hash_ in received['source'].items():
        assert image_sha256(source/name)==hash_,name
    assert image_sha256(prior_panel/'protocol.json')==received['review']
    assert image_sha256(transfer/'calibration.pt')==received['inventory_calibration']
    pretrained=CACHE/'supervised_initialization.pt'
    assert image_sha256(pretrained)==received['decoder']
    selection=read(source/'selection.json')
    held={k:archived(source,f'held_{k}',selection['held'],2) for k in ('reference','joint')}
    excluded={r['family'] for r in read(prior_panel/'protocol.json')['review']}
    cases=read(review)
    attempts=[held[row['policy']][2*row['index']+row['draw']] for row in cases]
    families={row['family'] for row in attempts}
    assert len(families)==len(cases) and not (families & excluded)
    assert families.isdisjoint(r['source_group'] for r in selection['warm'])
    panel=[]
    registered=[selection['held'][row['index']] for row in cases]
    for row,attempt,registered_row in zip(cases,attempts,registered,strict=True):
        # verified_panel addresses two draws per item. Each chosen attempt is scored once.
        checked=verified_panel([row | {'index':0,'draw':0}],[attempt])[0]
        assert image_sha256(CACHE/'pixels'/Path(registered_row['image_path']).name)==attempt['image_sha256']
        panel.append(checked | row)
    fit=read(bands_run/'calibration.json')['scales']
    primary=dict.fromkeys(BANDS,0.)
    primary['within_region']=fit['spatial_bands']['within_region']
    weights={'fixed_fine_detail':primary, **fit}
    atomic_json(out/'protocol.json', {'frozen_scale_sha256':image_sha256(bands_run/'calibration.json'),
        'review_sha256':image_sha256(review),'review':panel,'weights':weights,
        'scope':'Additional family-disjoint reviewed binding pairs from the same saved development '
        'cohort. These families previously appeared in aggregate all-edge reversal and inventory '
        'scores. The individual foils here were chosen from registered images before scoring. '
        'Only the edited fact is verified. The fine detail coefficient is carried forward with no refit.'})
    baseline=torch.load(source/'initial.pt',weights_only=True,map_location='cpu',mmap=True)
    calibration=torch.load(transfer/'calibration.pt',weights_only=True,map_location='cpu')
    center=calibration['train_mean']
    assert torch.equal(center,baseline['target_mean'].reshape(144,-1))
    model=load_model(read(ROOT/'configs/relational_reset.json'),pretrained)
    targets=torch.stack([feature_for(row,CACHE,model.contract).levels[0].float() for row in registered])
    result={}
    for wire in ('canonical','fixed_node_wire'):
        compiled=cases_for(attempts,panel,wire=='fixed_node_wire')
        messages=list(chain.from_iterable(r.values() for r in compiled))
        values=decode(model,messages,'graph',serialized=wire=='fixed_node_wire')
        terms=calculate(compiled,values,targets,center,calibration['scales']['graph'],baseline['target_scale']**2)
        records=[{'family':r['family'],'id':r['id'],'valid':True,'changed':c['graph']!=c['foil']} | t
                 for r,c,t in zip(attempts,compiled,terms,strict=True)]
        assert all(r['changed'] for r in records)
        atomic_json(out/f'{wire}_terms.json',records)
        result[wire]={}
        for name,w in weights.items():
            scored,result[wire][name]=held_result(records,w)
            atomic_json(out/f'{wire}_{name}_errors.json',scored)
    atomic_json(out/'summary.json',result | {'seconds':time.monotonic()-started})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('source','transfer','prior_panel','bands_run','review','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))

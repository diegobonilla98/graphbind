"""Lock a second panel with both typed degrees preserved for the frozen context readout."""
import argparse
from pathlib import Path
import shutil
import time

import torch

from experiments.cache_nla_scene_context import PROMPTS, text_vectors, verbal_graph
from experiments.probe_contextual_role_target import final_prefill
from experiments.probe_nla_instance_swaps import CACHE, CROSSED, SETTINGS, SOURCE, compile_case, read
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract, configure_reset_prompt
from graphbind.schema import SceneGraph


def lock(cache, out):
    inputs = CROSSED/'protocol.json'
    reviews = CROSSED/'visual_decisions.json'
    batches = read(cache/'cache_protocol.json')
    base = read(SOURCE/'selection.json')
    forbidden = (batches['train']+batches['reviewed_instances']+batches['emitted_graph_transfer'])
    excluded_rows = sum(base.values(),[])+read(CACHE/'selection.json')['splits']['final']
    families = {r['family'] for r in forbidden}|{r['source_group'] for r in excluded_rows}
    hashes = {r['image_sha256'] for r in forbidden}|{r['provenance']['image_sha256'] for r in excluded_rows}
    proto, decisions = read(inputs), read(reviews)
    rows,wires = [],[]
    for i,case in enumerate(proto['review'],1):
        checked = decisions[str(i)]
        if not checked['accepted']:
            continue
        row = case['row']
        family,digest = row['source_group'],row['provenance']['image_sha256']
        if family in families or digest in hashes:
            raise ValueError('Independent degree-preserving example overlaps a prior split')
        cf,diff = compile_case(SceneGraph.model_validate(row['graph']),
                               SceneGraph.model_validate(case['crossed_graph']))
        if not diff['degree_preserving'] or cf['canonical']['graph']==cf['canonical']['foil']:
            raise ValueError('This panel requires distinguishable degree-preserving swaps')
        if image_sha256(row['registered_pixels'])!=digest:
            raise ValueError('Verified photo bytes differ')
        families.add(family)
        hashes.add(digest)
        rows.append({'id':row['id'],'family':family,'image_sha256':digest,'review':checked['reason']})
        wires.append(cf['canonical'])
    atomic_json(out/'protocol.json',{'records':rows,'wires':wires,'queries':PROMPTS,'sources_sha256':{
        str(p):image_sha256(p) for p in (inputs,reviews,cache/'cache_protocol.json',SOURCE/'selection.json')},
        'scope':'All originally adjudicated degree-preserving cases, new to this contextual fit and disjoint '
                'from both its first eval panels and all natural-NLA pilot splits by photo hash and family. '
                'Photos were historical v26 TRAIN; no v26 weights or calibration are used in this experiment. '
                'Output from the Qwen foundation only. Reserved final families are excluded.'})
    return rows,wires


@torch.inference_mode()
def run(cache,out):
    start = time.monotonic()
    torch.set_num_threads(6)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    rows,wires = lock(cache,out)
    print('Locked degree-preserving cases',len(rows),flush=True)
    contract = NativeFeatureContract()
    model = LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                         local_model_path=read(SETTINGS)['local_model_path'])
    configure_reset_prompt(model)
    records = [feature_for({'provenance':r},CACHE,contract) for r in rows]
    targets = {'native_pooled':torch.stack([r.levels[0].float().mean(0) for r in records])}
    states = {}
    unique = sorted({code for c in wires for code in c.values()})
    for name,query in PROMPTS.items():
        targets[name] = torch.stack([final_prefill(model,rec,query) for rec in records])
        for serializer,fn in (('json',str),('verbal',verbal_graph)):
            bank = text_vectors(model,unique,query,fn)
            states[f'{name}_{serializer}'] = {k:torch.stack([bank[c[k]] for c in wires]) for k in wires[0]}
    path = out/'degree_preserving.pt'
    torch.save({'records':rows,'wires':wires,'targets':targets,'states':states},path)
    atomic_json(out/'complete.json',{'sha256':{'degree_preserving':image_sha256(path)},'seconds':time.monotonic()-start})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for n in ('cache','out'):
        p.add_argument(n,type=Path)
    run(**vars(p.parse_args()))

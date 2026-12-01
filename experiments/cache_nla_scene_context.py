"""Cache matching frozen image and graph Qwen states for general scene queries."""
import argparse
from dataclasses import replace
from itertools import chain
import json
from pathlib import Path
import shutil
import time

import torch

from experiments.probe_contextual_role_target import final_prefill, verify_pixels
from experiments.probe_nla_instance_swaps import CACHE, ROOT, SOURCE, SETTINGS, read
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract, configure_reset_prompt

INSTANCE = ROOT/'runs/nla_instance_swaps_20261130/protocol.json'
PROMPTS = {
    'relationships': ('Describe the important visible relationships, interactions and spatial arrangements '
                      'between the entities in this scene. Be clear about which individual is involved.'),
    'inventory': 'Describe the main visible entities and their individual appearance in this scene.',
}


def verbal_graph(code):
    graph = json.loads(code)
    names = {node['id']:', '.join([node['label'],*node['attributes']]) for node in graph['nodes']}
    inventory = '; '.join(names.values())
    relations = [f'{names[e["source"]]} {e["predicate"]} {names[e["target"]]}'
                 for e in graph['edges']]
    details = '\n'.join(relations)
    return f'Entities: {inventory}.\n{details}'.rstrip()


def text_vectors(controller, wires, query, serializer):
    tokenizer = controller.processor.tokenizer
    messages = [[{'role':'user','content':f'Scene description:\n{serializer(wire)}\n\n{query}'}]
                for wire in wires]
    encoded = [tokenizer.encode(controller.processor.apply_chat_template(
        message, tokenize=False, add_generation_prompt=True), add_special_tokens=False) for message in messages]
    vectors = []
    for i in range(0,len(encoded),8):
        seq = encoded[i:i+8]
        lengths = torch.tensor([len(x) for x in seq],device=controller.device)
        n = max(map(len,seq))
        if n > controller.model.config.text_config.max_position_embeddings:
            raise ValueError('Graph exceeds the complete text context')
        ids = torch.tensor([x+[tokenizer.pad_token_id]*(n-len(x)) for x in seq],device=controller.device)
        mask = (torch.arange(n,device=controller.device)[None]<lengths[:,None]).long()
        out = controller.model.model.language_model(input_ids=ids, attention_mask=mask, use_cache=False)
        vectors.extend(out.last_hidden_state[torch.arange(len(seq),device=controller.device),lengths-1]
                       .float().cpu())
    return dict(zip(wires,vectors,strict=True))


def load_primary_latents(case, contract, template, archives):
    path = Path(case['target_cache'])
    if path.name == f'{case["image_sha256"]}.pt':
        return feature_for({'provenance':case},path.parent.parent,contract)
    if path not in archives:
        archives[path] = torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    pack = archives[path]
    if 'ids' in pack:
        levels = pack['native_feature_levels'][pack['ids'].index(case['id'])]
        fingerprint = pack['contract']
    else:
        levels = pack['levels'][pack['sha256'].index(case['image_sha256'])]
        fingerprint = pack['native_contract']
    if fingerprint!=contract.fingerprint():
        raise ValueError('Archived visual field contract differs')
    contract.validate(levels)
    latents = replace(template.latents, pooled=levels[0],deepstack=list(levels[1:]),
                      image_hash=case['image_sha256'])
    return replace(template, levels=levels,latents=latents,image_sha256=case['image_sha256'])


@torch.inference_mode()
def run(cache, out):
    started = time.monotonic()
    torch.set_num_threads(6)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out/'cache_source.py')
    incoming = read(cache/'cache_complete.json')['sha256']
    for name, digest in incoming.items():
        if image_sha256(cache/f'{name}.pt')!=digest:
            raise ValueError('Original locked graph/target control changed')
    data = {name:torch.load(cache/f'{name}.pt', weights_only=True,mmap=True,map_location='cpu') for name in incoming}
    protocol = read(INSTANCE)
    contract = NativeFeatureContract()
    if protocol['target_contract']!=contract.fingerprint():
        raise ValueError('Native target mismatch')
    for path,digest in protocol['inputs_sha256'].items():
        if image_sha256(path)!=digest:
            raise ValueError(f'Archived visual inputs changed at {path}')
    atomic_json(out/'protocol.json',{'queries':PROMPTS,'graph_inputs_sha256':incoming,
        'instance_protocol_sha256':image_sha256(INSTANCE),'native_contract':contract.fingerprint(),
        'frozen_qwen_revision':contract.revision,
        'scope':'One frozen terminal prefill vector with the same fixed query in the image and graph '
                'paths. The photo enters the target path as the unchanged native activation package. '
                'The decoder path receives only canonical graph JSON or verbalized graph facts and the '
                'fixed query. Prompt text contains no per-image entities, labels, or roles. Both warm '
                'and held graph sets are identical to their archived comparisons.'})
    controller = LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                              local_model_path=read(SETTINGS)['local_model_path'])
    configure_reset_prompt(controller)
    def fetch(row):
        return feature_for({'provenance':row},CACHE,contract)
    proof_record = fetch(data['train']['records'][0])
    registered = read(SOURCE/'selection.json')['warm'][0]
    proof_path = CACHE/'pixels'/Path(registered['image_path']).name
    if not proof_path.exists():
        raise FileNotFoundError(proof_path)
    proof = verify_pixels(controller,proof_record,proof_path,contract,PROMPTS['relationships'])
    atomic_json(out/'pixel_replay.json',proof)
    print('Raw/cached pixel replay',proof,flush=True)
    primary = {r['image_sha256']:r for r in protocol['panel']}
    template,archives = proof_record,{}
    unique_wires = sorted({w for b in data.values() for c in b['wires'] for w in c.values() if w is not None})
    vectors = {}
    for query,prompt in PROMPTS.items():
        for serializer, fn in (('json',str),('verbal',verbal_graph)):
            vectors[(query,serializer)] = text_vectors(controller,unique_wires,prompt,fn)
            print(query,serializer,'graph states',len(unique_wires),flush=True)
    image_vectors = {}
    for name, block in data.items():
        result = {'records':block['records'],'wires':block['wires'],'targets':{},'states':{}}
        for i,row in enumerate(block['records']):
            key = row['image_sha256']
            if key not in image_vectors:
                rec = load_primary_latents(primary[key],contract,template,archives) if key in primary else fetch(row)
                if not torch.equal(rec.levels[0].float(),block['targets'][i]):
                    raise ValueError(f'Image activations differ for {row["id"]}')
                image_vectors[key] = {q:final_prefill(controller,rec,prompt) for q,prompt in PROMPTS.items()}
        for query in PROMPTS:
            result['targets'][query] = torch.stack([image_vectors[r['image_sha256']][query] for r in block['records']])
        result['targets']['native_pooled'] = block['targets'].mean(1)
        for (query,serializer), table in vectors.items():
            default = torch.zeros(contract.channels)
            result['states'][f'{query}_{serializer}'] = {
                arm:torch.stack([table.get(c[arm],default) for c in block['wires']]) for arm in block['wires'][0]}
        torch.save(result,out/f'{name}.pt')
        print(name,'image states',len(block['records']),flush=True)
    atomic_json(out/'complete.json',{'sha256':{n:image_sha256(out/f'{n}.pt') for n in data},
                                     'elapsed_seconds':time.monotonic()-started})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for n in ('cache','out'):
        p.add_argument(n,type=Path)
    run(**vars(p.parse_args()))

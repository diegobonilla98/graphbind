"""Fit an explicit directed-edge residual using frozen text embeddings and raw activation MSE."""
import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path
import shutil
import time

import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

from experiments.fit_nla_binding_residual import evaluate, field_parts, score_pass
from experiments.probe_nla_spatial import read
from graphbind.image_data import atomic_json, image_sha256

MODEL_ID = 'sentence-transformers/all-mpnet-base-v2'
AVAILABLE = Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-mpnet-base-v2'
RIDGES = (.1, 1., 10.)
MODES = ('directed_edges', 'endpoint_blind')


def render(code):
    if code is None:
        return Counter(), Counter()
    graph = json.loads(code)
    if set(graph)!= {'nodes','edges'}:
        raise ValueError('Expected production symbolic graph serialization')
    names = {n['id']: ', '.join([n['label'], *n['attributes']]) for n in graph['nodes']}
    directed, unbound = Counter(), Counter()
    for e in graph['edges']:
        subject, predicate, object_ = names[e['source']], e['predicate'], names[e['target']]
        directed[f'Subject: {subject}. Relationship: {predicate}. Object: {object_}.'] += 1
        unbound[predicate] += 1
    return directed, unbound


def encode(texts, snapshot):
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AutoModel.from_pretrained(snapshot, local_files_only=True).to(device).eval()
    vectors = []
    for start in range(0,len(texts),48):
        batch = tokenizer(texts[start:start+48],padding=True,truncation=False,return_tensors='pt').to(device)
        hidden = model(**batch).last_hidden_state
        weights = batch.attention_mask[...,None]
        vectors.extend(normalize((hidden*weights).sum(1)/weights.sum(1)).cpu())
    return dict(zip(texts,vectors,strict=True))


def compile_features(block, embeddings, legends, mode):
    def pooled(code):
        if not legends[code][mode]:
            return torch.zeros_like(next(iter(embeddings.values())))
        counts = legends[code][mode]
        return sum(embeddings[text]*count for text,count in sorted(counts.items()))/(sum(counts.values())**.5)
    return {k:torch.stack([pooled(case[k]) for case in block['wires']]) for k in block['wires'][0]}


def fit(features, target, penalty):
    gram = features @ features.T
    gram.diagonal().add_(penalty*gram.diag().mean().clamp_min(1e-9))
    return torch.linalg.solve(gram, target)


def choose(features, residual, baseline, fold_id, fine_options):
    trials = []
    # Start from the frozen bag or its original fine correction. Only the edge residual is fitted.
    for use_fine in fine_options:
        y = (residual-baseline if use_fine else residual).flatten(1)
        for penalty in RIDGES:
            loss = 0.
            for fold in range(4):
                train, held = fold_id!=fold, fold_id==fold
                dual = fit(features[train],y[train],penalty)
                predicted = (features[held]@features[train].T)@dual
                loss += float((y[held]-predicted).square().sum(dtype=torch.float64))
            trials.append({'ridge':penalty,'fine':use_fine,'cv_squared_error':loss})
    best = min(trials,key=lambda r:r['cv_squared_error'])
    y = (residual-baseline if best['fine'] else residual).flatten(1)
    return trials, best, fit(features,y,best['ridge'])


@torch.inference_mode()
def run(cache, out):
    started = time.monotonic()
    torch.set_num_threads(8)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    revision = (AVAILABLE/'refs/main').read_text().strip()
    snapshot = AVAILABLE/'snapshots'/revision
    files = read(cache/'cache_complete.json')['sha256']
    for key,digest in files.items():
        if image_sha256(cache/f'{key}.pt')!=digest:
            raise ValueError(f'Frozen readout cache changed for {key}')
    atomic_json(out/'protocol.json', {'inputs_sha256':files,'embedding':MODEL_ID,'revision':revision,
        'model_sha256':image_sha256(snapshot/'model.safetensors'),
        'method':'Frozen embeddings of explicit directed facts; sum scaled by square root of edge count. '
                 'Use dual ridge on raw full-field residual MSE. Endpoint-blind control keeps the same inventory '
                 'prediction and sees only edge predicate counts. Family CV selects ridge and, for the directed arm, whether '
                 'to retain the historical fine residual. No annotated targets or wrong graphs in fitting.',
        'criteria':'Lower paired 95% CI above zero vs bag and wrong, majority wins over both, and '
                   'lower CI above zero vs no tested edges when available. Existing development panels only.'})
    all_data = {k:torch.load(cache/f'{k}.pt',weights_only=True,mmap=True,map_location='cpu') for k in files}
    words = dict.fromkeys(chain.from_iterable(c.values() for d in all_data.values() for c in d['wires']))
    legends = {w:render(w) for w in words}
    texts = sorted({word for groups in legends.values() for arm in groups for word in arm})
    vectors = encode(texts,snapshot)
    torch.save({'texts':texts,'embeddings':torch.stack([vectors[t] for t in texts])},out/'feature_cache.pt')
    train = all_data.pop('train')
    bag = train['pred']['bag']
    fine = read(cache/'cache_protocol.json')['fine_reference']['within_region']
    fine_update = fine*field_parts(train['pred']['graph']-bag)['within_region']
    residual = train['targets']-bag
    fold_id = torch.tensor([int(r['image_sha256'][:8],16)%4 for r in train['records']])
    fit_receipts, summaries, models = {}, {}, {}
    for mode, name in enumerate(MODES):
        x = compile_features(train,vectors,legends,mode)['graph']
        fine_options = (False, True) if name == "directed_edges" else (False,)
        trials, best, coefficients = choose(x,residual,fine_update,fold_id,fine_options)
        fit_receipts[name] = {'selected':best,'trials':trials}
        models[name] = {'train_embeddings':x,'dual':coefficients,'fine':best['fine']}
        for panel, block in all_data.items():
            x_held = compile_features(block,vectors,legends,mode)
            bag = block['pred']['bag']
            pred = {'bag':bag}
            for k,matrix in x_held.items():
                if k=='bag':
                    continue
                pred[k] = bag + ((matrix@x.T)@coefficients).reshape_as(bag)
                if best['fine']:
                    pred[k] += fine*field_parts(block['pred'][k]-bag)['within_region']
            # The values in pred here are already reconstructed activations.
            rows, summary = evaluate(block | {'pred':pred},{},0.,1., precomputed=True)
            if name=='endpoint_blind':
                assert torch.equal(x_held['graph'],x_held['foil']) and torch.equal(pred['graph'],pred['foil'])
            summaries.setdefault(panel,{})[name] = summary | {'pass':bool(score_pass(summary))}
            atomic_json(out/f'{panel}_{name}.json',rows)
            print(panel,name,'correct vs both',summary['correct_beats_both'],'/',summary['rows'],
                  'FVE points vs bag/wrong',100*summary['graph_minus_bag']['estimate'],
                  100*summary['graph_minus_foil']['estimate'],flush=True)
    atomic_json(out/'fit.json',fit_receipts)
    torch.save({'model_id':MODEL_ID,'revision':revision,'models':models,'fine':fine},out/'fit.pt')
    atomic_json(out/'summary.json',{'results':summaries,'seconds':time.monotonic()-started})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))

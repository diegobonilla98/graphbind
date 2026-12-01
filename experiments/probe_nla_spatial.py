"""Fit a spatial decoder on the exact archived NLA graph/activation pairs."""
import argparse
from collections import Counter
import json
from math import fsum
from pathlib import Path
import shutil
import time

import torch

from experiments.train_nla_natural import CACHE, ROOT
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.nla_graph import compact_graph, parse_message
from graphbind.nla_spatial import (ANCHORS, QwenSpatialGraphEncoder, SpatialRidge,
                                  pack_field, query_features, unpack_field)
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import Edge, SceneGraph


def read(path):
    return json.loads(path.read_text())


def reverse(graph):
    return SceneGraph(nodes=graph.nodes,
                      edges=[Edge(source=e.target, target=e.source, predicate=e.predicate) for e in graph.edges])


def replace_edges(graph, changes):
    source = {(e.source, e.predicate, e.target) for e in graph.edges}
    removed, added = zip(*changes, strict=True)
    if not set(removed) <= source:
        raise ValueError('Reviewed edge absent from the canonical emitted graph')
    new = (source - set(removed)) | set(added)
    counts = lambda edges: Counter(edge[1] for edge in edges)
    if counts(new) != counts(source):
        raise ValueError('Edge edit changed the predicate multiset')
    foil = SceneGraph(nodes=graph.nodes, edges=[Edge(source=s, target=o, predicate=p) for s, p, o in sorted(new)])
    if compact_graph(graph) == compact_graph(foil):
        raise ValueError('Edge edit aliases the original canonical graph')
    return foil


def archived(source, name, selected, draws):
    items = read(source/f'{name}_attempts.json')
    for attempt, expected in zip(items, (r for r in selected for _ in range(draws)), strict=True):
        assert (attempt['id'], attempt['family'], attempt['image_sha256']) == (
            expected['id'], expected['source_group'], expected['provenance']['image_sha256'])
        if attempt['message'] is not None:
            assert not attempt['failure'] and compact_graph(parse_message(attempt['message'])) == attempt['message']
        else:
            assert attempt['failure']
    return items


def variant(row, scope):
    message = row['message']
    if message is None or scope == 'graph':
        return message
    graph = parse_message(message)
    edited = graph.model_copy(update={'edges': []}) if scope == 'bag' else reverse(graph)
    return compact_graph(edited)


def verified_panel(review, held):
    rows = []
    for case in review:
        src = held[case['index']*2 + case['draw']]
        graph = parse_message(src['message'])
        edits = [(case['edge'], case['foil'])]
        if 'second_edge' in case:
            edits.append((case['second_edge'], case['second_foil']))
        changes = [(tuple([str(s), p, str(t)]), tuple([str(a), q, str(b)]))
                   for (s,p,t), (a,q,b) in edits]
        foil = compact_graph(replace_edges(graph, changes))
        rows.append(case | {'id': src['id'], 'family': src['family'], 'image_sha256': src['image_sha256'],
                            'primary': src['message'], 'edited': foil, 'bag': variant(src, 'bag')})
    return rows


def fit(x, values, valid):
    folds = torch.arange(len(x), device=x.device) % 4
    trials = []
    for penalty in (.3, 3., 30.):
        dot, energy, base = 0., 0., 0.
        for fold in range(4):
            train, test = folds != fold, folds == fold
            model = SpatialRidge.fit(x[train], values[train], valid[train], penalty)
            residual = values[test] - model.center
            guess = (model.predict_tiles(x[test])-model.center) * valid[test, None, None]
            dot += float((residual * guess).sum(dtype=torch.float64))
            energy += float(guess.square().sum(dtype=torch.float64))
            base += float(residual.square().sum(dtype=torch.float64))
        amplitude = min(1., max(0., dot/max(energy, 1e-12)))
        gain = (2*amplitude*dot-amplitude**2*energy)/base
        trials.append({'ridge': penalty, 'amplitude': amplitude, 'train_oof_fve': gain})
    best = max(trials, key=lambda row: row['train_oof_fve'])
    model = SpatialRidge.fit(x, values, valid, best['ridge'])
    model.scale = best['amplitude']
    return model, {'chosen': best, 'trials': trials}


def summarize(records):
    baseline = fsum(r['base'] for r in records)
    keys = [key for key in records[0] if key not in ('family', 'id', 'base', 'valid', 'changed')]
    result = {'fve': {k: 1-fsum(r[k] for r in records)/baseline for k in keys},
              'rows': len(records), 'valid': sum(r['valid'] for r in records)}
    for target in ('bag', 'historical_graph', 'global_spatial_head', 'image_shuffle', 'reversed', 'foil'):
        if target not in keys:
            continue
        paired = []
        for row in records:
            paired.append({'family': row['family'], 'base': row['base'], 'gain': row[target]-row['graph']})
        result[f'graph_minus_{target}'] = family_interval(paired,'gain','base',20261130,10000)
        if target in ('reversed','foil'):
            differences = [row[target]-row['graph'] for row in records if row['changed']]
            result[f'{target}_ranks'] = [sum(x>1e-8 for x in differences),
                                          sum(abs(x)<=1e-8 for x in differences),
                                          sum(x< -1e-8 for x in differences)]
    return result


@torch.no_grad()
def run(source, out, review_path):
    start = time.monotonic()
    out.mkdir(exist_ok=False)
    shutil.copy(__file__, out/'source.py')
    shutil.copy(ROOT/'graphbind/nla_spatial.py', out/'nla_spatial.py')
    spec = NativeFeatureContract()
    assert read(source/'contract.json')['native'] == spec.fingerprint()
    selection = read(source/'selection.json')
    warm = archived(source, 'warm', selection['warm'], 1)
    held = {k: archived(source, f'held_{k}', selection['held'], 2) for k in ('reference', 'joint')}
    panel = verified_panel(read(review_path), held['reference'])
    assert not ({r['family'] for r in warm} & {r['family'] for r in held['reference']})
    receipts = ['selection.json', 'contract.json', 'warm_attempts.json', 'held_reference_attempts.json',
                'held_joint_attempts.json','held_before.json','held_joint_initial_decoder.json']
    atomic_json(out/'protocol.json', {
        'cohort': str(source), 'source_hashes': {name:image_sha256(source/name) for name in receipts},
        'review_sha256': image_sha256(review_path), 'target_contract': spec.fingerprint(),
        'target': 'final native grid, 144 x 2560, full field MSE', 'anchors': ANCHORS,
        'warm': [r['id'] for r in warm], 'held': [r['id'] for r in selection['held']],
        'review': panel, 'scope': 'All saved graphs and holds unchanged. Review labels one edge or pair '
        'per listed photo and does not certify other edges. They are evaluation only. Fit ridge and '
        'scale on warm TRAIN image folds. Invalid outputs use the historical TRAIN mean.',
    })
    device = torch.device('cuda')
    torch.set_num_threads(4)
    local = read(ROOT/'configs/relational_reset.json')['local_model_path']
    encoder = QwenSpatialGraphEncoder(LatentGraphLM(spec.model_id,spec.revision,local_model_path=local))
    all_rows = warm + held['reference'] + held['joint']
    messages = list(dict.fromkeys(m for row in all_rows for scope in ('graph','bag','reverse')
                                  if (m := variant(row, scope)) is not None))
    messages = list(dict.fromkeys(messages + [row['edited'] for row in panel]))
    states = {}
    for start_index in range(0,len(messages),32):
        chunk = messages[start_index:start_index+32]
        states.update(zip(chunk, encoder.encode(chunk), strict=True))
        print(f'Embedded {len(states)}/{len(messages)} graph-only messages', flush=True)
    torch.save(states, out/'message_states.pt')

    def encode(values, positional=True):
        complete = torch.tensor([m is not None for m in values], device=device)
        empty = torch.zeros_like(next(iter(states.values())))
        return query_features(torch.stack([states[m] if m is not None else empty for m in values]).to(device),
                              positional), complete

    targets = {}
    for name in ('warm','held'):
        tensors = torch.stack([feature_for(r,CACHE,spec).levels[0].float() for r in selection[name]])
        targets[name] = pack_field(tensors.to(device))
    checkpoint = torch.load(source/'initial.pt', map_location='cpu', mmap=True, weights_only=True)
    historic_center = checkpoint['target_mean'].reshape(1,144,-1).to(device)
    expected_center = pack_field(historic_center)[0]
    torch.testing.assert_close(targets['warm'].mean(0), expected_center, atol=2e-6, rtol=2e-6)
    models, calibration = {}, {}
    for score, scope, positional in [('graph','graph',True),('bag','bag',True),('global_spatial_head','graph',False)]:
        initialized = [variant(row,scope) for row in warm]
        x,mask = encode(initialized,positional)
        models[score], calibration[score] = fit(x,targets['warm'],mask)
        print(score,calibration[score]['chosen'],flush=True)
    atomic_json(out/'calibration.json', calibration)
    torch.save({'target_contract':spec.fingerprint(),'anchors':ANCHORS,
                'models':{k:v.state_dict() for k,v in models.items()}}, out/'readout.pt')
    normalizer = checkpoint['target_scale']**2

    def losses(decoder, messages, y, positional=True, direct=False):
        x, valid = encode(messages,positional)
        prediction = torch.where(valid[:,None,None],decoder.predict_tiles(x),expected_center)
        error = (prediction-y).square().sum((1,2),dtype=torch.float64)/normalizer
        if direct:
            replay = (unpack_field(prediction)-unpack_field(y)).square().flatten(1).sum(1,dtype=torch.float64)/normalizer
            torch.testing.assert_close(error,replay,atol=1e-11,rtol=1e-11)
        return error.tolist()

    summaries = {}
    values = targets['held'].repeat_interleave(2,dim=0)
    base = (values-expected_center).square().sum((1,2),dtype=torch.float64).div(normalizer).tolist()
    for name, rows in held.items():
        score_name = 'held_before' if name=='reference' else 'held_joint_initial_decoder'
        historic = read(source/f'{score_name}.json')
        assert [r['message'] for r in historic] == [r['message'] for r in rows]
        assert max(abs(a-b['base']) for a,b in zip(base,historic,strict=True)) < 2e-5
        graph_messages = [variant(row,'graph') for row in rows]
        reversed_messages = [variant(row,'reverse') for row in rows]
        stats = {
            'graph': losses(models['graph'],graph_messages,values,direct=True),
            'bag': losses(models['bag'],[variant(row,'bag') for row in rows],values),
            'global_spatial_head': losses(models['global_spatial_head'],graph_messages,values,False),
            'historical_graph': [r['losses']['joint'] for r in historic],
            'historical_bag': [r['losses']['bag'] for r in historic],
            'image_shuffle': losses(models['graph'],graph_messages[-2:]+graph_messages[:-2],values),
            'reversed': losses(models['graph'],reversed_messages,values),
        }
        records = [{'family':row['family'],'id':row['id'],'valid':row['message'] is not None,
                    'changed':graph_messages[i]!=reversed_messages[i], 'base':base[i]} |
                   {key:value[i] for key,value in stats.items()} for i,row in enumerate(rows)]
        summaries[name] = summarize(records)
        atomic_json(out/f'{name}_errors.json',records)

    arrays = targets['held'][[r['index'] for r in panel]]
    benchmark = {
        'graph': losses(models['graph'],[r['primary'] for r in panel],arrays,direct=True),
        'foil': losses(models['graph'],[r['edited'] for r in panel],arrays,direct=True),
        'bag': losses(models['bag'],[r['bag'] for r in panel],arrays),
        'global_spatial_head': losses(models['global_spatial_head'],[r['primary'] for r in panel],arrays,False),
    }
    records = [{'family':r['family'],'id':r['id'],'valid':True,'changed':True,'base':base[2*r['index']]} |
               {key:v[i] for key,v in benchmark.items()} for i,r in enumerate(panel)]
    atomic_json(out/'verified_errors.json', records)
    summaries['verified'] = summarize(records)
    groups = {}
    for group in ('direction','object','same-category'):
        subset = [r for r,c in zip(records,panel,strict=True) if c['kind'].startswith(group)]
        groups[group] = summarize(subset)
    summaries['verified_groups'] = groups
    summaries['elapsed_seconds'] = time.monotonic()-start
    atomic_json(out/'summary.json', summaries)
    print(json.dumps(summaries,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--review', type=Path, default=ROOT/'configs/nla_spatial_review.json')
    args = parser.parse_args()
    run(args.source,args.output,args.review)

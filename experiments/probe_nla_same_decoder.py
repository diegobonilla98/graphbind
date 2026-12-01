"""Test directed graph facts with one frozen, TRAIN-calibrated decoder."""
import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path
import shutil
import time

import torch

from experiments.probe_nla_spatial import archived, read, summarize, variant
from experiments.probe_nla_spatial_transfer import decode
from experiments.train_nla_natural import CACHE, ROOT
from experiments.train_relational_residual import load_model
from graphbind.image_data import atomic_json, image_sha256
from graphbind.nla_graph import parse_message
from graphbind.relational_evaluation import family_interval, feature_for


def lock_inventory(graph, edits=()):
    """Compile every arm against exactly the same node order, attributes and addresses."""
    nodes = sorted(graph.nodes, key=lambda node: (node.label, tuple(node.attributes), int(node.id)))
    indices = {node.id: f'n{i}' for i, node in enumerate(nodes)}
    inventory = [{'id': indices[n.id], 'label': n.label, 'attributes': n.attributes} for n in nodes]
    existing = {(edge.source, edge.predicate, edge.target) for edge in graph.edges}

    def wire(edges):
        translated = sorted((indices[s], p, indices[t]) for s,p,t in edges)
        facts = [{'source': s, 'predicate': p, 'target': t} for s,p,t in translated]
        return json.dumps({'nodes': inventory, 'edges': facts}, ensure_ascii=False, separators=(',', ':'))

    changed = existing.copy()
    if edits:
        for previous, _ in edits:
            changed.remove(tuple(previous))
        changed.update(tuple(replacement) for _,replacement in edits)
        if Counter(p for _,p,_ in changed) != Counter(p for _,p,_ in existing):
            raise ValueError('Wrong binding changed the predicate multiset')
    else:
        changed = {(t,p,s) for s,p,t in existing}
    return wire(existing), wire(()), wire(changed)


def cases_for(rows, panel, locked):
    cases = []
    for index,row in enumerate(rows):
        graph = row['message']
        label = 'reversed' if panel is None else 'foil'
        if not locked:
            bag = variant(row,'bag')
            foil = variant(row,'reverse') if panel is None else panel[index]['edited']
        elif graph is None:
            bag, foil = None, None
        else:
            edits = []
            if panel is not None:
                review = panel[index]
                keys = [('edge','foil')] + ([('second_edge','second_foil')] if 'second_edge' in review else [])
                for left, right in keys:
                    subject, predicate, target = review[left]
                    wrong_subject, wrong_predicate, wrong_target = review[right]
                    edits.append(((str(subject), predicate, str(target)),
                                  (str(wrong_subject), wrong_predicate, str(wrong_target))))
            graph, bag, foil = lock_inventory(parse_message(graph), edits)
        cases.append({'graph':graph,'bag':bag,label:foil})
    return cases


def scored_case(cohort, records, truth, predictions, mean, gain, normalizer):
    results = []
    base = ((truth-mean).square().flatten(1).sum(1,dtype=torch.float64)/normalizer).tolist()
    for i,(case,row) in enumerate(zip(cohort,records,strict=True)):
        prediction = {key:mean + gain*(predictions[code]-mean) if code is not None else mean
                      for key,code in case.items()}
        bag = prediction['bag']
        residual = truth[i].double()-bag.double()
        losses, updates = {}, {}
        for key,value in prediction.items():
            loss = float((truth[i]-value).square().sum(dtype=torch.float64)/normalizer)
            losses[key] = loss
            update = value.double()-bag.double()
            dot = float((residual*update).sum()/normalizer)
            energy = float(update.square().sum()/normalizer)
            delta = 2*dot-energy
            assert abs(delta-(float((truth[i]-bag).square().sum(dtype=torch.float64)/normalizer)-loss)) < 2e-6
            if key!='bag':
                updates[key] = {'alignment':dot,'edge_energy':energy,'gain_over_inventory':delta}
        foil_key = 'foil' if 'foil' in case else 'reversed'
        results.append({'id':row['id'],'family':row['family'],'base':base[i],'valid':case['graph'] is not None,
                        'changed':case['graph']!=case[foil_key]} | losses | {'edge_updates':updates})
    return results


def result_for(rows):
    plain = [{key:value for key,value in row.items() if key!='edge_updates'} for row in rows]
    result = summarize(plain)
    for key in ('graph','foil','reversed'):
        if key not in plain[0]:
            continue
        gap = [row['bag']-row[key] for row in plain if row['valid']]
        result[f'{key}_versus_no_edges_ranks'] = [sum(x>1e-8 for x in gap),
                                                sum(abs(x)<=1e-8 for x in gap),sum(x< -1e-8 for x in gap)]
    return result


@torch.no_grad()
def run(source, panel_run, transfer, out):
    started = time.monotonic()
    torch.set_num_threads(6)
    out.mkdir(exist_ok=False)
    shutil.copy(__file__,out/'source.py')
    panel_receipt = read(panel_run/'protocol.json')
    transfer_receipt = read(transfer/'protocol.json')
    assert image_sha256(panel_run/'protocol.json') == transfer_receipt['review_protocol_sha256']
    for name,digest in panel_receipt['source_hashes'].items():
        assert image_sha256(source/name) == digest
    pretrained = CACHE/'supervised_initialization.pt'
    assert image_sha256(pretrained) == transfer_receipt['pretrained_sha256']
    hyper = read(ROOT/'configs/relational_reset.json')
    selection = read(source/'selection.json')
    warm = archived(source,'warm',selection['warm'],1)
    held = {mode:archived(source,f'held_{mode}',selection['held'],2) for mode in ('reference','joint')}
    panel = panel_receipt['review']
    panel_rows = [held['reference'][2*r['index']+r['draw']] for r in panel]
    for row,verified in zip(panel_rows,panel,strict=True):
        assert (row['message'],row['id'],row['image_sha256']) == (
            verified['primary'],verified['id'],verified['image_sha256'])
    checkpoint = torch.load(transfer/'calibration.pt',map_location='cpu',weights_only=True)
    baseline = torch.load(source/'initial.pt',map_location='cpu',mmap=True,weights_only=True)
    assert torch.equal(baseline['target_mean'].reshape(144,-1),checkpoint['train_mean'])
    assert checkpoint['scales'] == read(transfer/'summary.json')['scales']
    mean = checkpoint['train_mean']
    gain = checkpoint['scales']['graph']
    normalizer = baseline['target_scale']**2
    atomic_json(out/'protocol.json',{'source_hashes':panel_receipt['source_hashes'],
        'checkpoint_sha256':transfer_receipt['pretrained_sha256'],
        'review_protocol_sha256':image_sha256(panel_run/'protocol.json'),
        'calibration_sha256':image_sha256(transfer/'calibration.pt'),'frozen_graph_scale':gain,
        'arms':['full graph','edge-free inventory','wrong binding'],'decoder_bank':'spatial_graph',
        'invalid_attempt':'fixed archived TRAIN mean',
        'scope':'Production canonical input and fixed-node-wire sensitivity. All arms use the same '
                'weights, fixed shrinkage and target. The inventory prediction is D(edge-free graph). '
                'Each experimental output equals this prediction plus its own decoder edge increment. '
                'Reviewed edits verify only the changed fact. The whole-reversal panel is descriptive.'})
    model = load_model(hyper,pretrained)
    spec = model.contract
    assert spec.fingerprint() == panel_receipt['target_contract']
    y = torch.stack([feature_for(row,CACHE,spec).levels[0].float() for row in selection['held']])
    targets = {mode:y.repeat_interleave(2,dim=0) for mode in held}
    targets['verified'] = y[[row['index'] for row in panel]]
    receipt = {}
    for scope in ('canonical','fixed_node_wire'):
        locked = scope=='fixed_node_wire'
        cohorts = {mode:cases_for(rows,None,locked) for mode,rows in held.items()}
        cohorts['verified'] = cases_for(panel_rows,panel,locked)
        assert all(c['graph']!=c['foil'] for c in cohorts['verified'])
        if locked:
            for group in cohorts.values():
                for case in group:
                    if case['graph'] is not None:
                        assert len({json.dumps(json.loads(code)['nodes']) for code in case.values()})==1
        # Reproduce the old native batch order for the graph and foil, then append inventory variants.
        if locked:
            messages = list(chain.from_iterable(c.values() for group in cohorts.values() for c in group))
        else:
            messages = [variant(r,'graph') for r in warm+held['reference']+held['joint']]
            messages += [variant(r,'reverse') for rows in held.values() for r in rows]
            messages += [row['edited'] for row in panel]
            messages += [c['bag'] for group in cohorts.values() for c in group]
        predictions = decode(model,messages,'graph',serialized=locked)

        record_groups = held | {'verified':panel_rows}
        results = {}
        for mode,cases in cohorts.items():
            losses = scored_case(cases,record_groups[mode],targets[mode],predictions,mean,gain,normalizer)
            if not locked:
                historical=read(transfer/f'{mode}_errors.json')
                key='foil' if mode=='verified' else 'reversed'
                maximum = max(abs(old[k]-new[k]) for old,new in zip(historical,losses,strict=True)
                              for k in ('base','graph',key))
                assert maximum<0.002,maximum
                results[f'{mode}_historical_max_abs_loss_replay_error']=maximum
            results[mode] = result_for(losses)
            if mode=='verified':
                for kind in ('direction','object','same-category'):
                    subset=[r for r,c in zip(losses,panel,strict=True) if c['kind'].startswith(kind)]
                    results[f'verified_{kind}'] = result_for(subset)
            atomic_json(out/f'{scope}_{mode}_errors.json',losses)
        receipt[scope] = results
        del predictions
    atomic_json(out/'summary.json',receipt | {'elapsed_seconds':time.monotonic()-started})
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('source','panel_run','transfer','out'):
        parser.add_argument(field,type=Path)
    run(**vars(parser.parse_args()))

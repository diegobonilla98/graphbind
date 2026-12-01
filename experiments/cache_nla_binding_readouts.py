"""Materialize frozen graph-only predictions for TRAIN residual fits and development controls."""
import argparse
from itertools import chain
from pathlib import Path
import shutil

import torch

from experiments.probe_nla_instance_swaps import (CACHE, ROOT, SOURCE, TRANSFER, SETTINGS,
                                                    cached_targets, read)
from experiments.probe_nla_same_decoder import cases_for
from experiments.probe_nla_spatial import archived, variant, verified_panel
from experiments.probe_nla_spatial_transfer import decode
from experiments.train_relational_residual import load_model
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.nla_graph import parse_message
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract

RUNS = ROOT/'runs'
PRIMARY = RUNS/'nla_instance_swaps_20261130'
BASE = RUNS/'nla_spatial_20261130'
REPLICATION = RUNS/'nla_fine_edge_replication_20261130'


def archived_inputs():
    selection = read(SOURCE/'selection.json')
    warm = archived(SOURCE, 'warm', selection['warm'], 1)
    held = {k:archived(SOURCE, f'held_{k}', selection['held'], 2) for k in ('reference', 'joint')}
    original = read(BASE/'protocol.json')['review']
    additional = []
    for case in read(REPLICATION/'review.json'):
        attempt = held[case['policy']][2*case['index']+case['draw']]
        additional.append(verified_panel([case | {'index':0, 'draw':0}], [attempt])[0] | case)
    cases = original+additional
    attempts = [held[case.get('policy', 'reference')][2*case['index']+case['draw']] for case in cases]
    if not all(a['message']==r['primary'] and a['image_sha256']==r['image_sha256']
               for a,r in zip(attempts,cases,strict=True)):
        raise ValueError('Archived test review differs from the message archive')
    warm_cases = [{'graph':variant(record,'graph'), 'bag':variant(record,'bag')} for record in warm]
    transfer_cases = cases_for(attempts, cases, False)

    def serialize(rows):
        return [{k:canonical_graph_json(parse_message(code)) if code is not None else None
                 for k,code in row.items()} for row in rows]
    key = lambda r: {'id':r['id'], 'family':r['family'], 'image_sha256':r['image_sha256']}
    return ((list(map(key,warm)), serialize(warm_cases), selection['warm']),
            (list(map(key,attempts)), serialize(transfer_cases), [selection['held'][r['index']] for r in cases]))


@torch.inference_mode()
def run(out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(6)
    shutil.copy2(__file__, out/'cache_source.py')
    manifest = read(PRIMARY/'protocol.json')
    from experiments.probe_nla_spatial_bands import BANDS
    contract = NativeFeatureContract()
    if contract.fingerprint()!=manifest['target_contract']:
        raise ValueError('Frozen target contract changed')
    for path,digest in manifest['inputs_sha256'].items():
        if image_sha256(path)!=digest:
            raise ValueError(f'Frozen input changed at {path}')
    checkpoint = CACHE/'supervised_initialization.pt'
    center = torch.load(TRANSFER/'calibration.pt', weights_only=True, map_location='cpu')['train_mean']
    t, v = archived_inputs()
    panel = [{k:r[k] for k in ('id','family','image_sha256','cohort','degree_preserving')}
             for r in manifest['panel']]
    blocks = [t[0], panel, v[0]]
    for key in ('family','image_sha256'):
        keys = [r[key] for r in chain.from_iterable(blocks)]
        if len(set(keys))!=len(keys):
            raise ValueError(f'Overlapping fit/eval data by {key}')
    inputs = [PRIMARY/'protocol.json', BASE/'protocol.json', REPLICATION/'review.json',
              SOURCE/'warm_attempts.json', SOURCE/'held_reference_attempts.json', SOURCE/'held_joint_attempts.json']
    receipts = {str(path):image_sha256(path) for path in inputs}
    atomic_json(out/'cache_protocol.json', {'frozen_inputs_sha256':manifest['inputs_sha256'] | receipts,
        'train':t[0], 'reviewed_instances':panel, 'emitted_graph_transfer':v[0],
        'inventory_scale':manifest['inventory_scale'], 'fine_reference':manifest['weights'], 'bands':BANDS})
    model = load_model(read(SETTINGS), checkpoint).eval().requires_grad_(False)

    def native(rows):
        return torch.stack([feature_for(row,CACHE,contract).levels[0].float() for row in rows])

    primary_targets,_ = cached_targets(manifest['panel'],contract)
    batch = [('train', t[0], t[1], native(t[2])),
             ('reviewed_instances', panel, [r['wires']['canonical'] for r in manifest['panel']], primary_targets),
             ('emitted_graph_transfer', v[0], v[1], native(v[2])),
             ('reviewed_instances_fixed', panel, [r['wires']['fixed_node_wire'] for r in manifest['panel']], primary_targets)]
    for name, records, cases, target in batch:
        raw = decode(model, list(chain.from_iterable(c.values() for c in cases)), 'graph', serialized=True)
        pred = {k:torch.stack([center if c[k] is None else center+manifest['inventory_scale']*(raw[c[k]]-center)
                               for c in cases]) for k in cases[0]}
        torch.save({'targets':target, 'pred':pred, 'mean':center, 'wires':cases,
                    'records':records},out/f'{name}.pt.tmp')
        (out/f'{name}.pt.tmp').replace(out/f'{name}.pt')
        print(name,len(records),flush=True)
    atomic_json(out/'cache_complete.json', {'sha256':{name:image_sha256(out/f'{name}.pt') for name,_,_,_ in batch}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    run(parser.parse_args().out)

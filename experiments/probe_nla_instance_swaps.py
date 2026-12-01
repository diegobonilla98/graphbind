"""Evaluate the frozen within-region correction on reviewed same-category alternatives."""
import argparse
from collections import Counter
from itertools import chain
import json
from math import isclose
from pathlib import Path
import shutil
import time

import torch

from experiments.probe_natural_role_support_refit import reviewed
from experiments.probe_nla_spatial import read
from experiments.probe_nla_spatial_bands import BANDS, calculate, held_result
from experiments.probe_nla_spatial_transfer import decode
from experiments.probe_projected_role_decoder import panels
from experiments.train_nla_natural import CACHE, ROOT
from experiments.train_relational_residual import SETTINGS, load_model
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

ARCHIVE = ROOT/'runs/relational_readiness_20261129'
RUNS = ROOT/'runs'
SOURCE = RUNS/'nla_natural_20261130_calibrated'
TRANSFER = RUNS/'nla_spatial_transfer_20261130'
BANDS_RUN = RUNS/'nla_spatial_bands_20261130'
CROSSED = ARCHIVE/'natural_crossed_roles'
CONTEXT = ARCHIVE/'contextual_role_replication'
SUPPORT = ARCHIVE/'natural_role_support_refit'
PROJECTED = ARCHIVE/'projected_role_decoder'


def candidates():
    for directory in (CROSSED, CROSSED/'hard_geometry'):
        protocol = read(directory/'protocol.json')
        decisions = read(directory/'visual_decisions.json')
        for index, case in enumerate(protocol['review'], 1):
            review = decisions[str(index)]
            if review['accepted']:
                yield directory, case['row'], SceneGraph.model_validate(case['crossed_graph']), review

    protocol = read(CONTEXT/'protocol.json')
    decisions = read(CONTEXT/'visual_decisions.json')['reviews']
    wrong = {r['id']:r['agreed_wrong_graph'] for r in protocol['review_candidates']}
    for row in protocol['review']:
        review = decisions[row['id']]
        if review['decision'] == 'accepted':
            yield CONTEXT, row, SceneGraph.model_validate(wrong[row['id']]), review

    support, support_metadata = reviewed()
    decisions = {r['image_id']:r for r in read(SUPPORT/'visual_decisions.json')['records']}
    for row, foil in support['fresh']:
        yield SUPPORT, row, foil, decisions[support_metadata[row['id']]['image_id']]

    _, projected = panels()
    decisions = read(PROJECTED/'visual_decisions.json')['cases']
    for case in projected:
        if case['panel'] == 'new_categories':
            row = case['row']
            yield PROJECTED, row, case['foil'], decisions[row['id'].split(':')[-1]]


def edge_facts(graph):
    return {(e.source, e.predicate, e.target) for e in graph.edges}


def compile_case(correct, wrong):
    correct, wrong = correct.symbols_only(), wrong.symbols_only()
    if correct.nodes != wrong.nodes:
        raise ValueError('Role alternatives must retain identical nodes and visible attributes')
    true_facts, wrong_facts = edge_facts(correct), edge_facts(wrong)
    removed = true_facts - wrong_facts
    added = wrong_facts - true_facts
    if len(removed) not in (1, 2) or len(removed) != len(added):
        raise ValueError('Expected a single reassignment or a two-edge crossing')
    labels = {n.id:n.label for n in correct.nodes}
    def typed_facts(facts):
        return Counter((labels[s], p, labels[t]) for s,p,t in facts)
    if typed_facts(removed) != typed_facts(added):
        raise ValueError('Wrong edges changed category–predicate facts')
    degree_preserving = all(
        Counter((e[i], e[1]) for e in removed) == Counter((e[i], e[1]) for e in added)
        for i in (0, 2))
    if degree_preserving != (len(removed) == 2):
        raise ValueError('Expected both typed degree multisets to match in two-edge crosses')
    remaining = correct.model_copy(update={'edges':[
        e for e in correct.edges if (e.source, e.predicate, e.target) in true_facts & wrong_facts]})
    bag = correct.model_copy(update={'edges':[]})
    variants = {'graph':correct, 'bag':bag, 'foil':wrong, 'without_test_edges':remaining}
    canonical = {k:canonical_graph_json(v) for k,v in variants.items()}

    # Reuse the exact inventory and temporary addresses in all fixed-wire arms.
    nodes = sorted(correct.nodes, key=lambda n:(n.label, tuple(n.attributes)))
    ids = {n.id:f'n{i}' for i,n in enumerate(nodes)}
    inventory = [{'id':ids[n.id], 'label':n.label, 'attributes':n.attributes} for n in nodes]
    fixed = {}
    for key, graph in variants.items():
        edges = [{'source':ids[s], 'predicate':p, 'target':ids[t]}
                 for s,p,t in sorted(edge_facts(graph), key=lambda e:(int(ids[e[0]][1:]),e[1],int(ids[e[2]][1:])))]
        fixed[key] = json.dumps({'nodes':inventory, 'edges':edges}, ensure_ascii=False, separators=(',', ':'))
    return {'canonical':canonical, 'fixed_node_wire':fixed}, {
        'changed_from':sorted(removed), 'changed_to':sorted(added), 'same_category':True,
        'degree_preserving':degree_preserving, 'unrelated_edge_count':len(remaining.edges)}


def indexes(rows):
    return {r['source_group'] for r in rows}, {r['provenance']['image_sha256'] for r in rows}


def lock_panel():
    original = read(CACHE/'selection.json')['splits']
    natural = read(SOURCE/'selection.json')
    blocked = {k:indexes(original[k]) for k in ('train', 'joint', 'final')}
    blocked.update({f'nla_{k}':indexes(v) for k,v in natural.items()})
    blocked['accepted'] = (set(), set())
    panel, excluded = [], []
    for directory, row, foil, review in candidates():
        family, digest = row['source_group'], row['provenance']['image_sha256']
        overlapping = [k for k,(families,bytes_) in blocked.items() if family in families or digest in bytes_]
        if overlapping:
            excluded.append({'id':row['id'], 'family':family, 'image_sha256':digest, 'overlap':overlapping})
            continue
        photo = Path(row['registered_pixels'])
        if image_sha256(photo) != digest:
            raise ValueError(f'Registered image and prior review disagree for {row["id"]}')
        wires, audit = compile_case(SceneGraph.model_validate(row['graph']), foil)
        blocked['accepted'][0].add(family)
        blocked['accepted'][1].add(digest)
        panel.append({'id':row['id'], 'family':family, 'image_sha256':digest, 'pixels':str(photo),
            'cohort':str(directory.relative_to(ARCHIVE)), 'review':review['reason'], 'wires':wires, **audit})
    return panel, excluded


def cached_targets(panel, contract):
    targets, receipts = [], {}
    hard = CROSSED/'hard_geometry/scored/held_qwen_levels.pt'
    contextual = CONTEXT/'frozen_targets.pt'
    hard_pack, context_pack = [torch.load(path, weights_only=True, mmap=True, map_location='cpu')
                               for path in (hard, contextual)]
    if hard_pack['native_contract'] != contract.fingerprint() or context_pack['contract'] != contract.fingerprint():
        raise ValueError('A packaged target has a different frozen vision contract')
    for case in panel:
        cohort = case['cohort']
        if cohort == 'natural_crossed_roles/hard_geometry':
            path = hard
            levels = hard_pack['levels'][hard_pack['sha256'].index(case['image_sha256'])]
        elif cohort == CONTEXT.name:
            path = contextual
            levels = context_pack['native_feature_levels'][context_pack['ids'].index(case['id'])]
        else:
            source = ARCHIVE/cohort
            path = source/'native_features'/f'{case["image_sha256"]}.pt'
            levels = feature_for({'provenance':case}, source, contract).levels
        contract.validate(levels)
        targets.append(levels[0].float())
        if str(path) not in receipts:
            receipts[str(path)] = image_sha256(path)
        case['target_cache'] = str(path)
    return torch.stack(targets), receipts


def direct_replay(cases, values, targets, scores, center, scale, fine, normalizer):
    max_error = 0.
    for case,y,expected in zip(cases, targets, scores, strict=True):
        bag = (center + scale*(values[case['bag']]-center)).double()
        for arm, message in case.items():
            raw = (center + scale*(values[message]-center)).double()
            field = (raw-bag).reshape(12,12,-1)
            within = torch.empty_like(field)
            for i in range(0,12,4):
                for j in range(0,12,4):
                    tile = field[i:i+4,j:j+4]
                    within[i:i+4,j:j+4] = tile-tile.mean((0,1),keepdim=True)
            pred = bag+fine*within.reshape_as(bag)
            error = abs(float((y.double()-pred).square().sum()/normalizer)-expected[arm])
            max_error = max(max_error, error)
    if max_error > 1e-7:
        raise ValueError(f'Direct projected target error disagrees by {max_error}')
    return max_error


def summarize(rows, weights):
    from graphbind.relational_evaluation import family_interval

    scored, result = held_result(rows, weights)
    comparisons = []
    for row in scored:
        gap = row['without_test_edges']-row['graph']
        comparisons.append({'family':row['family'], 'base':row['base'], 'gain':gap})
    result['graph_minus_without_test_edges'] = family_interval(comparisons, 'gain', 'base', 20261130, 10000)
    result['graph_versus_without_test_edges_ranks'] = [
        sum(r['gain'] > 1e-8 for r in comparisons),
        sum(abs(r['gain']) <= 1e-8 for r in comparisons),
        sum(r['gain'] < -1e-8 for r in comparisons)]
    return scored, result


@torch.inference_mode()
def run(out):
    started = time.monotonic()
    torch.set_num_threads(6)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out/'source.py')
    prior = read(BANDS_RUN/'protocol.json')
    checkpoint = CACHE/'supervised_initialization.pt'
    calibration = TRANSFER/'calibration.pt'
    fine_path = BANDS_RUN/'calibration.json'
    receipts = {str(checkpoint):prior['decoder'], str(calibration):prior['inventory_calibration']}
    receipts.update({str(SOURCE/name):prior['source'][name] for name in ('contract.json','selection.json')})
    for path, digest in receipts.items():
        if image_sha256(path) != digest:
            raise ValueError(f'Frozen input changed at {path}')
    inputs = (CACHE/'selection.json', fine_path, BANDS_RUN/'protocol.json', SOURCE/'initial.pt', SETTINGS)
    receipts.update({str(path):image_sha256(path) for path in inputs})
    for directory in (CROSSED, CROSSED/'hard_geometry', CONTEXT, SUPPORT, PROJECTED):
        manifest = 'review_manifest.json' if directory in (SUPPORT,PROJECTED) else 'protocol.json'
        for name in (manifest, 'visual_decisions.json'):
            path = directory/name
            receipts[str(path)] = image_sha256(path)
    fine = read(fine_path)['scales']['spatial_bands']['within_region']
    weights = dict.fromkeys(BANDS, 0.) | {'within_region':fine}
    prior_fit = torch.load(calibration, weights_only=True, map_location='cpu')
    baseline = torch.load(SOURCE/'initial.pt', weights_only=True, mmap=True, map_location='cpu')
    center = prior_fit['train_mean']
    if not torch.equal(center, baseline['target_mean'].reshape(144,-1)):
        raise ValueError('Frozen TRAIN image mean differs between runs')
    scale = prior_fit['scales']['graph']
    normalizer = baseline['target_scale']**2
    contract = NativeFeatureContract()
    if contract.fingerprint() != read(SOURCE/'contract.json')['native']:
        raise ValueError('Frozen visual activation contract changed')
    panel, rejected = lock_panel()
    targets, target_receipts = cached_targets(panel, contract)
    atomic_json(out/'protocol.json', {'panel':panel,'excluded':rejected,'weights':weights,
        'inventory_scale':scale,'target_contract':contract.fingerprint(), 'target_shape':list(targets.shape),
        'inputs_sha256':receipts | target_receipts,
        'scope':'Archived development photos. Exclude original v26 TRAIN, joint and reserved final '
                'families and all natural-NLA pilot families by family or exact pixel hash. '
                'Visually adjudicated instance edits on supplied graphs. No fitting or generation. '
                'Primary comparison uses the exact canonical graph serializer. Locked inventory order '
                'is a sensitivity check. The no-edges control drops all edges; the extra no-test-edges '
                'control keeps the same unrelated edges as the correct and wrong graphs. Ties use '
                'an absolute normalized squared-error difference of at most 1e-8.'})
    print(f'Locked {len(panel)} independent photos, excluded {len(rejected)}. Running frozen inference.', flush=True)
    model = load_model(read(SETTINGS), checkpoint).eval().requires_grad_(False)
    if model.contract.fingerprint() != contract.fingerprint():
        raise ValueError('Decoder loaded with a different vision contract')
    results, differences = {}, {}
    for wire in ('canonical', 'fixed_node_wire'):
        cases = [r['wires'][wire] for r in panel]
        values = decode(model, list(chain.from_iterable(c.values() for c in cases)), 'graph', serialized=True)
        terms = calculate(cases, values, targets, center, scale, normalizer)
        rows = [{'family':r['family'], 'id':r['id'], 'valid':True, 'changed':c['graph']!=c['foil']} | t
                for r,c,t in zip(panel,cases,terms,strict=True)]
        scored, main = summarize(rows, weights)
        # Alias rows count as ties in the overall ranking.
        main['foil_ranks'][1] += sum(not row['changed'] for row in rows)
        differences[wire] = direct_replay(cases, values, targets, scored, center, scale, fine, normalizer)
        subsets = {}
        for key in sorted({r['cohort'] for r in panel} | {'degree_preserving','single_edge'}):
            subset = [row for r,row in zip(panel,rows,strict=True)
                      if r['cohort'] == key or key == ('degree_preserving' if r['degree_preserving'] else 'single_edge')]
            if subset:
                _, subsets[key] = summarize(subset, weights)
                subsets[key]['foil_ranks'][1] += sum(not row['changed'] for row in subset)
        results[wire] = {'all':main, 'subsets':subsets, 'canonical_alias_count':sum(not r['changed'] for r in rows)}
        atomic_json(out/f'{wire}_terms.json', rows)
        atomic_json(out/f'{wire}_errors.json', scored)
        print(wire, main, flush=True)
    if any(image_sha256(path) != digest for path, digest in receipts.items()):
        raise ValueError('A frozen input changed during inference')
    atomic_json(out/'verification.json', {'direct_loss_max_abs_error':differences,
        'frozen_input_hashes_rechecked':True,'unique_photo_families':len(panel),
        'train_or_reserved_overlap':0,'target_cache_only':True})
    atomic_json(out/'summary.json', results | {'seconds':time.monotonic()-started})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    run(parser.parse_args().out)

from collections import Counter
from pathlib import Path
import json
from graphbind.image_data import atomic_json
from graphbind.symbolic_audit import DIRECTIONAL_INVERSE, SPATIAL_PREDICATES

ROOT = Path(__file__).resolve().parents[1]
RUNS = [ROOT / 'runs' / name for name in ['pretraining_symbolic_control_20261103_v9',
    'pretraining_symbolic_20261103_v10', 'pretraining_spatial_order_20261103_v11']]
OUTPUT = ROOT / 'runs/symbolic_relations_20261103/identity_probe.json'


def inspect_identity() -> dict:
    results = {}
    for run in RUNS:
        for split in ['train', 'val']:
            path = run / 'symbolic_audit' / f'{run.name}_{split}_graphs.jsonl'
            totals = Counter()
            predicates = Counter()
            cases = []
            for line in path.open():
                row = json.loads(line)
                prediction, target = row['prediction'], row['annotation']
                pred_nodes, true_nodes = prediction['nodes'], target['nodes']
                candidates = {n['id']: [p['id'] for p in pred_nodes if p['label'] == n['label']
                    and set(n['attributes']).issubset(p['attributes'])] for n in true_nodes}
                reverse = Counter(p for values in candidates.values() for p in values)
                unique = {t: ps[0] for t, ps in candidates.items() if len(ps) == 1 and reverse[ps[0]] == 1}
                totals['source_nodes_without_profile_candidate'] += sum(not ps for ps in candidates.values())
                totals['source_nodes_with_multiple_profile_candidates'] += sum(len(ps) > 1 for ps in candidates.values())
                totals['mutually_unique_profile_matches'] += len(unique)
                pn, tn = {n['id']: n['label'] for n in pred_nodes}, {n['id']: n['label'] for n in true_nodes}
                edges = {(e['source'], e['target'], e['predicate']) for e in prediction['edges']}
                bags = {(pn[s], p, pn[o]) for s, o, p in edges}
                predicates.update(p for _, _, p in edges)
                for edge in target['edges']:
                    s, o, p = edge['source'], edge['target'], edge['predicate']
                    if p not in SPATIAL_PREDICATES:
                        continue
                    totals['supplied_core_spatial_edges'] += 1
                    totals['label_triplet_spatial_upper_bound'] += int((tn[s], p, tn[o]) in bags)
                    if s not in unique or o not in unique:
                        continue
                    a, b = unique[s], unique[o]
                    match = (a, b, p) in edges
                    consistent = match and (b, a, p) not in edges and (a, b, DIRECTIONAL_INVERSE.get(p, '')) not in edges
                    totals['spatial_edges_with_mutually_unique_profiles'] += 1
                    totals['matched_spatial_edges_with_mutually_unique_profiles'] += int(match)
                    totals['consistent_spatial_edges_with_mutually_unique_profiles'] += int(consistent)
                    cases.append({'id': row['id'], 'subject': s, 'subject_label': tn[s], 'predicate': p,
                        'object': o, 'object_label': tn[o], 'prediction_subject': a, 'prediction_object': b,
                        'matched': match, 'consistent': consistent})
            results[f'{run.name}_{split}'] = {'counts': dict(totals), 'predicted_predicates': dict(predicates), 'cases': cases}
    report = {'results': results, 'scope': 'Conservative orientation probe with endpoint binding from labels and supplied positive attributes only, before consulting edges. Relations may disambiguate additional nodes, so ambiguous profiles are not automatically false identities. This probe is not precision or exhaustive physical grounding. No boxes, negative labels, ontology aliases or graph truncation.'}
    atomic_json(OUTPUT, report)
    print(json.dumps({k: v['counts'] for k, v in results.items()}, indent=2))
    return report


if __name__ == '__main__':
    inspect_identity()

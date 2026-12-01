from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import statistics
from graphbind.image_data import atomic_json

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / 'runs/pretraining_symbolic_control_20261103_v9'
DATA = ROOT / 'data/pretraining/external_v1'
OUTPUT = ROOT / 'evidence/pretraining_formulation_audit.json'


def describe_manifest(path: Path) -> tuple[dict, dict[str, Counter], set[str]]:
    labels = {key: Counter() for key in ['objects', 'attributes', 'predicates']}
    sources = defaultdict(list)
    families, images, sizes = set(), set(), []
    status, complete = Counter(), Counter()
    incident_nodes, duplicate_class_records = 0, 0
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            example = record.get('example', record)
            graph = example['graph']
            families.add(example['source_group'])
            images.add(example['image_path'])
            nodes, edges = graph['nodes'], graph['edges']
            sizes.append(len(nodes))
            sources[example['provenance']['dataset']].append(len(nodes))
            classes = [n['label'] for n in nodes]
            labels['objects'].update(classes)
            duplicate_class_records += len(set(classes)) < len(classes)
            for node in nodes:
                labels['attributes'].update(node['attributes'])
                complete['attribute_nodes'] += bool(node['attributes_complete'])
            labels['predicates'].update(e['predicate'] for e in edges if e['status'] == 'present')
            status.update(e['status'] for e in edges)
            incident_nodes += len({e[k] for e in edges if e['status'] == 'present' for k in ['source', 'target']})
            complete['node_records'] += bool(graph['nodes_complete'])
            complete['edge_records'] += bool(graph['edges_complete'])
    facts = sum(labels['predicates'].values())
    report = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'records': len(sizes), 'images': len(images), 'families': len(families),
        'nodes': sum(sizes), 'median_nodes': statistics.median(sizes), 'max_nodes': max(sizes),
        'isolated_supplied_nodes': sum(sizes) - incident_nodes,
        'records_with_repeated_categories': duplicate_class_records,
        'explicit_edge_status_counts': dict(status), 'completeness_flags': dict(complete),
        'positive_edges': facts, 'top3_edge_fraction': sum(n for _, n in labels['predicates'].most_common(3)) / max(1, facts),
        'top_predicates': labels['predicates'].most_common(12),
        'observed_label_counts': {key: len(values) for key, values in labels.items()},
        'singleton_label_counts': {key: sum(n == 1 for n in values.values()) for key, values in labels.items()},
        'per_source': {key: {'records': len(values), 'nodes': sum(values), 'median_nodes': statistics.median(values),
            'largest_two_node_fraction': sum(sorted(values, reverse=True)[:2]) / max(1, sum(values))} for key, values in sources.items()}}
    return report, labels, families


def audit_formulation() -> dict:
    vocabulary = json.loads((DATA / 'vocabulary.json').read_text())
    reports, label_sets, families = {}, {}, {}
    for name, path in [('pilot_train', COHORT / 'train.jsonl'), ('pilot_val', COHORT / 'val.jsonl'),
                       ('full_train', DATA / 'train.jsonl')]:
        reports[name], label_sets[name], families[name] = describe_manifest(path)
    if families['pilot_train'] & families['pilot_val']:
        raise ValueError('Pilot training/validation families overlap')
    reports['pilot_train']['training_vocabulary_coverage'] = {
        key: len(set(values) & set(vocabulary[key])) / max(1, len(set(vocabulary[key]) - {'<null>', '<unknown>'}))
        for key, values in label_sets['pilot_train'].items()}
    reports['pilot_val']['unseen_in_pilot_training'] = {
        key: {'label_count': len(set(values) - set(label_sets['pilot_train'][key])),
            'occurrences': sum(n for label, n in values.items() if label not in label_sets['pilot_train'][key]),
            'total_occurrences': sum(values.values())} for key, values in label_sets['pilot_val'].items()}
    report = {'manifests': reports, 'vocabulary_sizes': {key: len(vocabulary[key]) for key in label_sets['pilot_train']},
        'vocabulary_sha256': hashlib.sha256((DATA / 'vocabulary.json').read_bytes()).hexdigest(),
        'scope': 'Read-only coverage and formulation audit. Validation labels describe coverage only; they never extend the ontology or fit any model. No records, masks, splits, checkpoints or workers changed.',
        'interpretation': 'Small-cohort failure does not establish impossibility of image-latent to symbolic-graph learning. Pure positive-only independent relation BCE has no precision-identifying signal on unobserved facts; an explicit prior is a modeling assumption, not a substitute for calibrated supervision.'}
    atomic_json(OUTPUT, report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    audit_formulation()

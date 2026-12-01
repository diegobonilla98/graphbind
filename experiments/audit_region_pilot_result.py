from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import html
import json
from graphbind.image_data import atomic_json, image_sha256

CONFIG = Path(__file__).resolve().parents[1] / 'configs/region_pretraining_joint.json'


def aggregate(rows: list[dict]) -> dict:
    counts = Counter()
    for row in rows:
        counts.update(row['counts'])
    result = {'records': len(rows), 'counts': dict(counts),
        'mean_reconstruction_mse': sum(r['mse'] for r in rows) / len(rows),
        'mean_predicted_nodes': counts['predicted_nodes'] / len(rows),
        'mean_predicted_edges': counts['predicted_edges'] / len(rows),
        'unknown_node_fraction': sum(r['unknown'] for r in rows) / counts['predicted_nodes'],
        'approximate_alignments': sum(not r['alignment_exact'] for r in rows)}
    for name, matched, supplied in [('node_label_coverage', 'matched_label_nodes', 'supplied_nodes'),
        ('positive_edge_coverage', 'matched_edges', 'supplied_edges'),
        ('positive_attribute_coverage', 'matched_attributes', 'supplied_attributes'),
        ('positive_spatial_coverage', 'matched_spatial_edges', 'supplied_spatial_edges'),
        ('auxiliary_grounded_node_coverage', 'auxiliary_grounded_label_nodes', 'supplied_nodes'),
        ('auxiliary_grounded_edge_coverage', 'auxiliary_grounded_positive_edges', 'supplied_edges')]:
        result[name] = counts[matched] / counts[supplied] if matched in counts and counts[supplied] else None
    return result


def audit_result(settings: dict) -> dict:
    output = Path(settings['output_dir'])
    state = json.loads((output / 'state.json').read_text())
    if state['stage'] != 'completed':
        raise ValueError('Wait for the completed optimizer and full actual-prediction audit')
    groups, controlled_ids, fingerprints = defaultdict(list), defaultdict(set), Counter()
    examples, cards = [], []
    graph_directory = output / 'prediction_graphs'
    graph_directory.mkdir(exist_ok=True)
    with (output / 'actual_predictions.jsonl').open() as handle:
        for line in handle:
            record = json.loads(line)
            control, source = record['control'], record['source']
            groups[(control, source)].append({'id': record['id'],
                'counts': record['symbolic_audit']['counts'],
                'alignment_exact': record['symbolic_audit']['alignment_exact'],
                'mse': record['reconstruction_mse'], 'unknown': record['unknown_nodes']})
            if control != 'correct':
                controlled_ids[source].add(record['id'])
            else:
                encoded = json.dumps(record['prediction'], sort_keys=True)
                fingerprint = hashlib.sha256(encoded.encode()).hexdigest()
                fingerprints[fingerprint] += 1
                (graph_directory / f'{fingerprint}.json').write_text(encoded)
                counts = record['symbolic_audit']['counts']
                preview = {'nodes': record['prediction']['nodes'][:8], 'edges': record['prediction']['edges'][:12]}
                picture = html.escape(Path(record['image_path']).as_uri(), quote=True)
                cards.append(f"<article><h2>{html.escape(record['id'])}</h2><img loading='lazy' src='{picture}'><p>"
                    f"{counts['predicted_nodes']} nodes; {record['unknown_nodes']} unknow; {counts['predicted_edges']} edges. "
                    f"Supplied-positive overlap: labels {counts['matched_label_nodes']}/{counts['supplied_nodes']}, "
                    f"edges {counts['matched_edges']}/{counts['supplied_edges']}. "
                    f"<a href='prediction_graphs/{fingerprint}.json'>Complete graph JSON: every node and edge</a></p>"
                    f"<details><summary>Display excerpt: 8 nodes and 12 edges</summary><pre>{html.escape(json.dumps(preview, indent=2))}</pre></details></article>")
                if not any(r['source'] == source for r in examples):
                    examples.append({'id': record['id'], 'source': source,
                        'counts': record['symbolic_audit']['counts'], 'unknown_nodes': record['unknown_nodes']})
    paired = {}
    for source, ids in controlled_ids.items():
        sources = {}
        for control in ['correct', 'wrong_image', 'mean_features', 'zero_features']:
            selected = [r for r in groups[(control, source)] if r['id'] in ids]
            if {r['id'] for r in selected} != ids:
                raise ValueError(f'Paired control coverage differs for {source}/{control}')
            sources[control] = aggregate(selected)
        paired[source] = sources
    telemetry = []
    with (output / 'training_stdout.txt').open() as handle:
        for line in handle:
            if line.startswith('{'):
                value = json.loads(line)
                if 'peak_allocated_gib' in value:
                    telemetry.append(value)
    epochs = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
    report = {'checkpoint': str(output / 'last.pt'), 'checkpoint_sha256': image_sha256(output / 'last.pt'),
        'actual_prediction_audit_sha256': image_sha256(output / 'actual_prediction_audit.json'),
        'all_validation': {source: aggregate(rows) for (control, source), rows in groups.items() if control == 'correct'},
        'paired_controls': paired, 'fixed_examples': examples,
        'distinct_literal_graphs': len(fingerprints), 'max_literal_graph_repetition': max(fingerprints.values()),
        'peak_allocated_gib': max(r['peak_allocated_gib'] for r in telemetry),
        'maximum_swap_used_gib': max(r['swap_used_gib'] for r in telemetry),
        'minimum_available_ram_gib': min(r['available_ram_gib'] for r in telemetry),
        'completed_epoch_metrics': epochs, 'automatic_scaling': False,
        'scope': 'Paired comparisons use exactly the same 16 target images per source for correct/wrong/mean/zero inputs. Coverage of supplied positives is not precision. Literal-graph fingerprints include arbitrary IDs/order and are not an isomorphism or physical-identity test. The initial-checkpoint baseline includes the supervised warmstart. Peak allocation is sampled telemetry, not total unified-memory usage.'}
    atomic_json(output / 'pilot_result.json', report)
    (output / 'prediction_review.html').write_text("<!doctype html><meta charset='utf-8'><title>GraphBind trained prediction review</title>"
        "<style>body{font:16px system-ui;max-width:1100px;margin:auto;background:#f5f5f5}article{padding:20px;margin:20px 0;background:white}"
        "img{max-width:560px;max-height:360px}pre{white-space:pre-wrap;max-height:500px;overflow:auto}</style>"
        "<h1>Actual trained predictions: all 192 validation images</h1><p>Pure YOLOE+PF-RPN discovered regions enter inference. "
        "No supplied boxes or labels enter the parser. Source annotations are partial: positive overlap is not precision. "
        "Every complete predicted graph is saved separately; excerpts only reduce display size. These graphs fail the fidelity gate; scaling remains disabled.</p>"
        + ''.join(cards))
    return report


if __name__ == '__main__':
    result = audit_result(json.loads(CONFIG.read_text()))
    print(json.dumps({key: result[key] for key in ['all_validation', 'peak_allocated_gib', 'distinct_literal_graphs']}, indent=2))

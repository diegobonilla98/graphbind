from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import html
import json
import textwrap
import time
import torch
from PIL import Image, ImageDraw, ImageFont
from .image_data import atomic_json
from .pretraining_pilot import PilotNotifications
from .region_autoencoder import decode_region_graph
from .region_training import load_row, predict_regions, load_region_checkpoint
from .symbolic_audit import symbolic_alignment
from .schema import SceneGraph


def cohort_audit(settings: dict) -> dict:
    output = Path(settings['output_dir'])
    selection = json.loads((output / 'selection.json').read_text())['splits']
    reports, training_labels, training_triples = {}, set(), set()
    for split, records in selection.items():
        sources = Counter()
        objects, predicates, attributes = Counter(), Counter(), Counter()
        sizes, groups = [], set()
        for record in records:
            example = record['example']
            graph = example['graph']
            sources[example['provenance']['dataset']] += 1
            groups.add(example['source_group'])
            objects.update(n['label'] for n in graph['nodes'])
            attributes.update(a for n in graph['nodes'] for a in n['attributes'])
            predicates.update(e['predicate'] for e in graph['edges'] if e['status'] == 'present')
            sizes.append(len(graph['nodes']))
            if split == 'train':
                training_labels.update(n['label'] for n in graph['nodes'])
                names = {n['id']: n['label'] for n in graph['nodes']}
                training_triples.update((names[e['source']], e['predicate'], names[e['target']]) for e in graph['edges'] if e['status'] == 'present')
        reports[split] = {'records': len(records), 'families': len(groups), 'per_source': dict(sources),
            'nodes': sum(sizes), 'max_nodes': max(sizes), 'empty_annotation_records': sizes.count(0),
            'objects_observed': len(objects), 'attributes_observed': len(attributes), 'predicates_observed': len(predicates),
            'positive_edges': sum(predicates.values()), 'top_predicates': predicates.most_common(6)}
    audit = {'splits': reports, 'training_labels': sorted(training_labels), 'training_triples': sorted(training_triples),
        'scope': 'Source-balanced hash sample, no stress injection; all source graphs and physical instance IDs retained. Pretrained model vocabulary is declared separately, never inferred from evaluation annotations.'}
    atomic_json(output / 'cohort_audit.json', audit)
    return audit


def graph_picture(records: list[dict], destination: Path):
    chosen = []
    for source in ['gqa', 'paco', 'psg']:
        chosen.append(next(r for r in records if r['source'] == source and r['control'] == 'correct'))
    image = Image.new('RGB', (1500, 880), '#f7f7f7')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
    title = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
    for col, record in enumerate(chosen):
        x = col * 500 + 12
        draw.text((x, 10), f"{record['source']} | {record['id']}", fill='black', font=title)
        with Image.open(record['image_path']) as source:
            photo = source.convert('RGB')
            photo.thumbnail((475, 330))
        image.paste(photo, (x, 45))
        graph = SceneGraph.model_validate(record['prediction'])
        unknown = sum(n.label == 'unknow' for n in graph.nodes)
        counts = record['symbolic_audit']['counts']
        lines = [f'Actual discovered-region prediction', f'{len(graph.nodes)} nodes; {unknown} unknow; {len(graph.edges)} edges',
            f"Supplied positives recovered: nodes {counts['matched_label_nodes']}/{counts['supplied_nodes']}, edges {counts['matched_edges']}/{counts['supplied_edges']}",
            'Display excerpt; full graph retained in JSON.', '']
        named = [n for n in graph.nodes if n.label != 'unknow']
        for n in named[:8]:
            lines.append(f"{n.id}: {n.label}" + (f" [{', '.join(n.attributes[:3])}]" if n.attributes else ''))
        labels = {n.id: n.label for n in graph.nodes}
        lines.append('')
        ordered = sorted(graph.edges, key=lambda e: (labels[e.source] == 'unknow') + (labels[e.target] == 'unknow'))
        for e in ordered[:7]:
            lines.append(f'{e.source} {labels[e.source]} --{e.predicate}--> {e.target} {labels[e.target]}')
        y = 390
        for line in lines:
            for part in textwrap.wrap(line, width=49) or ['']:
                draw.text((x, y), part, fill='black', font=font)
                y += 19
    image.save(destination)


@torch.inference_mode()
def report_region_pilot(bundle: dict, settings: dict) -> dict:
    output = Path(settings['output_dir'])
    parser, decoder, facts, vocabulary = [bundle[k] for k in ['parser', 'decoder', 'facts', 'vocabulary']]
    parser.eval()
    decoder.eval()
    manifest, mean = bundle['manifest'], bundle['mean']
    audit = cohort_audit(settings)
    training_labels = set(audit['training_labels'])
    training_triples = {tuple(t) for t in audit['training_triples']}
    feature_sum, feature_count = torch.zeros(768), 0
    for path in manifest['train']:
        cached = torch.load(path, weights_only=True)
        feature_sum += cached['features'].float().sum(0)
        feature_count += len(cached['features'])
    template = (feature_sum / feature_count).cuda()
    initial_parser, _, _ = load_region_checkpoint(output / 'initial.pt', 'cuda')
    initial_parser.eval()
    initial_counts = defaultdict(Counter)
    paths = manifest['val']
    rows, totals, slice_totals, reconstruction = [], defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    control_used = Counter()
    notifier = PilotNotifications(output, settings['telegram'])
    started = time.monotonic()
    try:
        for index, path in enumerate(paths):
            row = load_row(path)
            source = row['example'].provenance['dataset']
            initial = predict_regions(initial_parser, row, 'discovered').objects.argmax(-1)
            initial_labels = [vocabulary.objects[i] for i in initial.tolist()]
            initial_labels = ['unknow' if n == '<unknown>' else n for n in initial_labels]
            target_labels = Counter(n.label for n in row['example'].graph.nodes)
            initial_counts[source]['supplied_nodes'] += len(row['example'].graph.nodes)
            initial_counts[source]['matched_label_nodes'] += sum((target_labels & Counter(initial_labels)).values())
            initial_counts[source]['predicted_nodes'] += len(initial_labels)
            initial_counts[source]['known_predicted_nodes'] += sum(n != 'unknow' for n in initial_labels)
            controls = ['correct']
            if control_used[source] < 16:
                controls.extend(['wrong_image', 'mean_features', 'zero_features'])
                control_used[source] += 1
            for control in controls:
                supplied = row['example'].graph
                input_row = row
                if control == 'wrong_image':
                    input_row = load_row(paths[(index + 7) % len(paths)])
                    prediction = predict_regions(parser, input_row, 'discovered')
                elif control in {'mean_features', 'zero_features'}:
                    features = row['features'] * 0
                    if control == 'mean_features':
                        features = features + template
                    prediction = parser(features, row['boxes'])
                else:
                    prediction = predict_regions(parser, row, 'discovered')
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings['amp']):
                    graph, _ = decode_region_graph(parser, prediction, settings['chunk_pairs'])
                    reconstructed = decoder(graph, facts)
                alignment = symbolic_alignment(graph, supplied, exact_limit=2000, restarts=2, refinement_steps=3)
                counts = alignment['counts']
                if control == 'correct':
                    grounded = {n.id: row['assignment'][n.id] for n in supplied.nodes
                        if row['assignment'][n.id] < len(graph.nodes) and graph.nodes[row['assignment'][n.id]].label == n.label}
                    edges = {(e.source, e.predicate, e.target) for e in graph.edges}
                    counts['auxiliary_grounded_label_nodes'] = len(grounded)
                    counts['auxiliary_grounded_positive_edges'] = sum((f'n{grounded[e.source]}', e.predicate, f'n{grounded[e.target]}') in edges
                        for e in supplied.edges if e.status == 'present' and e.source in grounded and e.target in grounded)
                totals[(control, source)].update(counts)
                key = f'{control}:{source}'
                reconstruction[key]['error'] += float((reconstructed - row['target']).square().sum())
                reconstruction[key]['denominator'] += float((row['target'] - mean).square().sum())
                reconstruction[key]['records'] += 1
                if control == 'correct':
                    mapping = alignment['target_to_prediction']
                    predicted_edges = {(e.source, e.predicate, e.target) for e in graph.edges}
                    source_labels = {n.id: n.label for n in supplied.nodes}
                    for n in supplied.nodes:
                        group = 'seen_label' if n.label in training_labels else 'unseen_in_pilot_training'
                        slice_totals[group]['nodes'] += 1
                        slice_totals[group]['matched_nodes'] += n.id in mapping
                    for e in supplied.edges:
                        if e.status != 'present':
                            continue
                        triple = (source_labels[e.source], e.predicate, source_labels[e.target])
                        group = 'seen_label_triple' if triple in training_triples else 'heldout_label_combination'
                        slice_totals[group]['edges'] += 1
                        slice_totals[group]['matched_edges'] += (mapping.get(e.source), e.predicate, mapping.get(e.target)) in predicted_edges
                rows.append({'id': row['example'].id, 'source': source, 'image_path': row['example'].image_path,
                    'control': control, 'prediction': graph.symbols_only().model_dump(), 'supplied_partial_graph': supplied.model_dump(),
                    'symbolic_audit': alignment, 'discovered_regions': len(input_row['features']),
                    'unknown_nodes': sum(n.label == 'unknow' for n in graph.nodes),
                    'reconstruction_mse': float((reconstructed - row['target']).square().mean())})
            if index == 0 or (index + 1) % 16 == 0:
                elapsed = time.monotonic() - started
                eta = (len(paths) - index - 1) * elapsed / (index + 1)
                atomic_json(output / 'state.json', {'stage': 'actual_prediction_audit', 'completed': index + 1,
                    'records': len(paths), 'eta_seconds': eta})
                notifier.send(f'GraphBind actual discovered-region predictions: audited {index + 1}/{len(paths)} validation images; ETA {eta / 60:.1f} min. Wrong-image/appearance controls included on 16 fixed images per source.')
        invariants = []
        torch.set_float32_matmul_precision('highest')
        for record in [r for r in rows if r['control'] == 'correct'][:6]:
            graph = SceneGraph.model_validate(record['prediction'])
            original = decoder(graph, facts)
            restored = decoder(SceneGraph.model_validate_json(graph.model_dump_json()), facts)
            permuted = graph.model_copy(update={'nodes': list(reversed(graph.nodes)), 'edges': list(reversed(graph.edges))})
            ids = {n.id: f'renamed_{i}' for i, n in enumerate(permuted.nodes)}
            permuted = SceneGraph(nodes=[n.model_copy(update={'id': ids[n.id]}) for n in permuted.nodes],
                edges=[e.model_copy(update={'source': ids[e.source], 'target': ids[e.target]}) for e in permuted.edges])
            difference = float((original - decoder(permuted, facts)).abs().max())
            invariants.append({'id': record['id'], 'json_max_abs': float((original - restored).abs().max()), 'permutation_and_rename_max_abs': difference})
        torch.set_float32_matmul_precision('high')
        if any(r['json_max_abs'] != 0 or r['permutation_and_rename_max_abs'] > 1e-5 for r in invariants):
            raise ValueError('Actual prediction strict-boundary audit failed')
        summary = {'by_control_source': {f'{c}:{s}': dict(v) for (c, s), v in totals.items()},
            'pretrained_initial_node_baseline': {k: dict(v) for k, v in initial_counts.items()},
            'label_and_composition_slices': {k: dict(v) for k, v in slice_totals.items()},
            'reconstruction': {k: {'fve': 1 - v['error'] / v['denominator'], 'records': v['records']} for k, v in reconstruction.items()},
            'invariants': invariants, 'cohort': audit['splits'], 'automatic_scaling': False,
            'scope': 'Actual thresholded image-to-graph predictions use YOLOE+PF-RPN regions only, never supplied boxes or labels. One injective box-free mapping per graph; approximate cases identified per record. Partial-positive coverage is not precision. Mean/zero controls remove detector label evidence but retain discovered geometry. Validation families are held out from this optimizer, not guaranteed unseen during foundation-model pretraining.'}
        with (output / 'actual_predictions.jsonl').open('w') as handle:
            for row in rows:
                handle.write(json.dumps(row) + '\n')
        atomic_json(output / 'actual_prediction_audit.json', summary)
        graph_picture(rows, output / 'actual_predictions.png')
        cards = []
        for r in rows:
            if r['control'] != 'correct':
                continue
            graph = r['prediction']
            counts = r['symbolic_audit']['counts']
            facts_text = json.dumps(graph, indent=2)
            cards.append(f"<article><h2>{html.escape(r['id'])}</h2><img src='{Path(r['image_path']).as_uri()}'><p>{len(graph['nodes'])} predicted nodes, {r['unknown_nodes']} unknow, {len(graph['edges'])} predicted edges. Supplied positive edge coverage {counts['matched_edges']}/{counts['supplied_edges']}; annotations partial.</p><details><summary>Complete graph JSON: every node and edge</summary><pre>{html.escape(facts_text)}</pre></details></article>")
        (output / 'actual_predictions.html').write_text("<!doctype html><meta charset='utf-8'><title>GraphBind actual held-out predictions</title><style>body{font:16px system-ui;max-width:1200px;margin:auto;background:#f6f6f6}article{background:white;padding:20px;margin:20px}img{max-width:600px;max-height:420px}pre{white-space:pre-wrap;max-height:650px;overflow:auto}</style><h1>Actual discovered-region predictions</h1><p>No annotation boxes/labels enter inference. All candidates retained, including literal unknow. Supplied graphs are partial; positive coverage does not establish precision. Full JSON is included for every validation image.</p>" + ''.join(cards))
        facts.save()
        atomic_json(output / 'state.json', {'stage': 'completed', 'automatic_scaling': False, 'validation_images': len(paths)})
        notifier.send('GraphBind representative pilot completed. Actual graph gallery and full JSON exported. Per-source positive coverage, reconstruction FVE, seen/unseen/compositional slices, wrong/mean/zero controls and strict JSON/permutation checks saved in actual_prediction_audit.json. No automatic scaling.', photo=output / 'actual_predictions.png')
        return summary
    finally:
        notifier.close()

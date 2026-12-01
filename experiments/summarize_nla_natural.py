"""Verify an archived natural-image pilot and write its graph review."""
import argparse
from collections import Counter
from html import escape
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median

from experiments.train_nla_natural import CACHE
from graphbind.image_data import atomic_json, image_sha256
from graphbind.nla_graph import compact_graph, parse_message
from graphbind.relational_evaluation import family_interval


def report(run):
    selected = json.loads((run/'selection.json').read_text())
    cohort = {r['id']: r for rows in selected.values() for r in rows}
    summary = json.loads((run/'summary.json').read_text())
    files = {
        'reference': 'held_before', 'reference_final_decoders': 'held_reference_final_decoders',
        'joint_final_decoders': 'held_joint_final_decoders', 'joint_initial_decoder': 'held_joint_initial_decoder',
    }
    records = {}
    for arm, stem in files.items():
        rows = json.loads((run/f'{stem}.json').read_text())
        denominator = fsum(row['base'] for row in rows)
        assert summary[arm]['attempts'] == len(rows)
        for scorer, fve in summary[arm]['fve'].items():
            assert isclose(fve, 1-fsum(r['losses'][scorer] for r in rows)/denominator, abs_tol=1e-7)
        for row in rows:
            assert row['image_sha256'] == cohort[row['id']]['provenance']['image_sha256']
            if row['message'] and row['graph'] is not None:
                assert compact_graph(parse_message(row['message'])) == row['message']
        records[arm] = rows

    def compare(before, after, axis='joint', other=None):
        pairs = []
        for a, b in zip(records[before], records[after], strict=True):
            assert a['id'] == b['id'] and a['base'] == b['base']
            pairs.append({'family': a['family'], 'gain': a['losses'][axis]-b['losses'][other or axis],
                          'base': a['base']})
        return family_interval(pairs, 'gain', 'base', 20261130, 10000)

    training = json.loads((run/'training.json').read_text())
    k = json.loads((run/'settings.json').read_text())['samples']
    complete = [row for step in training for row in step['student_attempts']]
    varied = 0
    distinct = []
    for step in training:
        for start in range(0, len(step['cost']), k):
            block = step['cost'][start:start+k]
            varied += max(block)-min(block) > 1e-8
            distinct.append(len({row['message'] for row in step['student_attempts'][start:start+k]}))
    def triples(graph):
        if graph is None:
            return set()
        labels = {node['id']: node['label'] for node in graph['nodes']}
        return {(labels[e['source']], e['predicate'], labels[e['target']]) for e in graph['edges']
                if e['status'] == 'present'}

    # Reference annotations are consulted only by this retrospective evaluation.
    fitting_triples = set().union(*(triples(row['graph']) for name in ('warm', 'online') for row in selected[name]))
    fitting_labels = {x for a, _, b in fitting_triples for x in (a,b)}
    fitting_predicates = {p for _, p, _ in fitting_triples}

    controls = {}
    for arm in ('reference', 'joint_final_decoders'):
        rows = records[arm]
        valid = [r for r in rows if not r['failure']]
        values = Counter(r['failure'] for r in rows if r['failure'])
        graph_rows = [r for r in valid if r['graph'] is not None]
        unseen_matched = unseen_supplied = 0
        for row in rows:
            novel_compositions = {(a,p,b) for a,p,b in triples(cohort[row['id']]['graph']) - fitting_triples
                                  if a in fitting_labels and b in fitting_labels and p in fitting_predicates}
            unseen_supplied += len(novel_compositions)
            unseen_matched += len(novel_compositions & triples(row['graph']))
        margins = [r['losses']['reversed']-r['losses']['joint'] for r in graph_rows if r['graph']['edges']]
        controls[arm] = {'failure_counts': dict(values), 'valid': len(valid),
                         'exact_source_triples_novel_composition': [unseen_matched, unseen_supplied],
                         'reverse_margin_on_edged_graphs': {'n': len(margins),
                            'original_wins': sum(m > 1e-8 for m in margins),
                            'tie': sum(abs(m) <= 1e-8 for m in margins),
                            'mean': fsum(margins)/max(1,len(margins))},
                         'median_message_bytes': median(r['wire_bytes'] for r in valid) if valid else None,
                         'mean_nodes_valid': fsum(len(r['graph']['nodes']) for r in graph_rows)/max(1,len(graph_rows)),
                         'mean_edges_valid': fsum(len(r['graph']['edges']) for r in graph_rows)/max(1,len(graph_rows))}
    common = [(a,b) for a,b in zip(records['reference'], records['joint_initial_decoder'], strict=True)
              if a['failure'] is None and b['failure'] is None]
    shared_base = fsum(a['base'] for a,b in common)
    common_valid_gain = (fsum(a['losses']['joint']-b['losses']['joint'] for a,b in common) / shared_base
                         if shared_base else None)
    receipt = {
        'steps': len(training), 'train_attempts': len(complete),
        'train_valid': sum(not r['failure'] for r in complete),
        'train_groups': len(distinct), 'groups_with_cost_variation': varied,
        'groups_with_distinct_messages_or_failure': sum(n>1 for n in distinct),
        'max_generation_likelihood_error_nats': training[0]['replay_max_sequence_nats'],
        'controls': controls,
        'common_valid_gain_initial_decoder': {'matched_attempts': len(common), 'gain': common_valid_gain},
        'different_messages': sum(a['message'] != b['message'] for a,b in zip(
            records['reference'], records['joint_initial_decoder'], strict=True)),
        'parser_gain_initial_decoder': compare('reference', 'joint_initial_decoder'),
        'parser_gain_joint_decoder': compare('reference_final_decoders', 'joint_final_decoders'),
        'parser_gain_decoder_only': compare('reference_final_decoders', 'joint_final_decoders', 'decoder_only'),
        'total_gain_vs_matched_decoder_only': compare('reference_final_decoders', 'joint_final_decoders',
                                                      'decoder_only', 'joint'),
    }
    atomic_json(run/'independent_summary.json', receipt)
    html = ['<!doctype html><meta charset=utf-8><title>GraphBind held development photos</title>',
            '<style>body{font:16px system-ui;margin:2rem auto;max-width:1150px}article{display:grid;'
            'grid-template-columns:18rem 1fr 1fr;gap:1rem;border-top:1px solid #bbb;padding:1rem 0}'
            'img{max-width:100%;max-height:19rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>',
            '<h1>Natural-image GraphBind development review</h1>',
            '<p>Each row pairs the same registered image and sampling seed. The shown losses use final joint decoder weights.</p>']
    for i, (a, b) in enumerate(zip(records['reference_final_decoders'], records['joint_final_decoders'], strict=True)):
        row = cohort[a['id']]
        image = CACHE/'pixels'/Path(row['image_path']).name
        if not image.is_file():
            continue
        if i % 2 == 0:
            assert image_sha256(image) == a['image_sha256']
        html.append(f'<article><div>{escape(a["id"])} · draw {i%2+1}<br><img loading="lazy" src="{image.as_uri()}"></div>')
        for policy, result in [('Reference', a), ('Learned', b)]:
            html.append(f'<div><b>{policy}</b> · MSE {result["losses"]["joint"]:.4f}'
                        f'<p>{escape(result["failure"] or "Complete message")}</p>'
                        f'<pre>{escape(result["raw"])}</pre></div>')
        html.append('</article>')
    (run/'review.html').write_text('\n'.join(html))
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    report(parser.parse_args().run)

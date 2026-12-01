"""Check exact indexed graph round trips and native Qwen token prefixes offline."""
import json

import torch
from transformers import AutoTokenizer

from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.indexed_graph import IndexedGraphFormat, indexed_graph_json
from graphbind.json_grammar import JSONGrammar
from graphbind.relational_autoencoder import relational_schema
from graphbind.relational_data import reset_vocabulary
from graphbind.schema import Edge, Node, SceneGraph

from experiments.calibrate_relational_target import OUTPUT
from experiments.train_relational_residual import SETTINGS


def run() -> dict:
    settings = json.loads(SETTINGS.read_text())
    tokenizer = AutoTokenizer.from_pretrained(settings['local_model_path'], local_files_only=True)
    graph_format = IndexedGraphFormat(relational_schema(reset_vocabulary(settings)))
    eos = tokenizer.eos_token_id
    grammar = JSONGrammar(tokenizer, [eos])
    long_graph = SceneGraph(
        nodes=[Node(id=f'n{i}', label='person', attributes=['red', 'blue'] if i == 0 else [])
               for i in range(32)],
        edges=[Edge(source=f'n{i}', target=f'n{i+1}', predicate='left of') for i in range(31)]
            + [Edge(source='n0', target='n1', predicate='holding')],
    )
    rows = [dict(id='empty', graph=SceneGraph(nodes=[]).model_dump()),
            dict(id='32_instances_32_edges', graph=long_graph.model_dump())]
    compositions = json.loads((OUTPUT/'compositions'/'manifest.json').read_text())['splits']
    rows.append(compositions['seen_codes'][0])
    vocabulary_coverage = {}
    for source in ('psg', 'gqa'):
        data = json.loads((OUTPUT/f'{source}_readiness_cohort'/'manifest.json').read_text())
        for split in ('train', 'development'):
            unknown = {}
            for row in data[split]:
                graph = SceneGraph.model_validate(row['graph']).symbols_only()
                missing = {
                    'objects': sorted({n.label for n in graph.nodes} - graph_format.labels),
                    'attributes': sorted({a for n in graph.nodes for a in n.attributes} - graph_format.attributes),
                    'predicates': sorted({e.predicate for e in graph.edges} - graph_format.predicates),
                }
                if any(missing.values()):
                    unknown[row['id']] = missing
            vocabulary_coverage[f'{source}_{split}'] = {
                'records': len(data[split]), 'records_outside_existing_vocabulary': len(unknown),
                'out_of_vocabulary': unknown,
            }
            if split == 'development':
                admitted = [r for r in data[split] if r['id'] not in unknown]
                ordered = sorted(admitted, key=lambda row: (len(row['graph']['edges']), row['id']))
                rows.append(ordered[len(ordered)//2])
    records = []
    for row in rows:
        graph = SceneGraph.model_validate(row['graph'])
        text = indexed_graph_json(graph)
        if canonical_graph_json(graph_format.parse(text)) != canonical_graph_json(graph):
            raise ValueError(f"Indexed round trip changed {row['id']}")
        allowed = grammar.prefix_function(graph_format.schema)
        ids = tokenizer.encode(text, add_special_tokens=False)
        prefix = [eos]
        for i, token in enumerate(ids + [eos]):
            if token not in allowed(0, torch.tensor(prefix)):
                raise ValueError(f"Indexed token guard rejected {row['id']} at token {i}: {tokenizer.decode([token])!r}")
            prefix.append(token)
        records.append(dict(id=row['id'], nodes=len(graph.nodes), edges=len(graph.edges),
                            tokens_including_eos=len(ids)+1,
                            object_json_tokens_including_eos=len(tokenizer.encode(
                                canonical_graph_json(graph), add_special_tokens=False))+1))
    return dict(status='passed', records=records, all_checked_graphs_round_tripped=True,
                natural_vocabulary_coverage=vocabulary_coverage,
                scope='Supplied graph token-prefix acceptance and exact symbol round trip. No learned rollout.')


if __name__ == '__main__':
    torch.set_num_threads(2)
    report = run()
    atomic_json(OUTPUT/'indexed_graph_native_grammar.json', report)
    print(json.dumps(report, indent=2))

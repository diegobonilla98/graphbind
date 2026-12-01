"""Measure which same-category instances have indistinguishable symbolic roles."""
from collections import Counter, defaultdict
from itertools import combinations
import json

from experiments.prepare_natural_relational_readiness import DESTINATION
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.schema import SceneGraph

MARK = '__audit_individualization_marker__'


def indistinguishable_pairs(graph: SceneGraph) -> tuple[int, list[list[str]]]:
    nodes_by_label = defaultdict(list)
    for node in graph.nodes:
        nodes_by_label[node.label].append(node)
        if MARK in node.attributes:
            raise ValueError('The audit marker must be absent from graph attributes')
    checked, equal = 0, []
    for same_label in nodes_by_label.values():
        if len(same_label) < 2:
            continue
        marked_codes = {}
        for marked in same_label:
            nodes = [node.model_copy(update={'attributes': [*node.attributes, MARK]}) if node.id == marked.id else node
                     for node in graph.nodes]
            marked_codes[marked.id] = canonical_graph_json(graph.model_copy(update={'nodes': nodes}))
        for first, second in combinations(marked_codes, 2):
            checked += 1
            if marked_codes[first] == marked_codes[second]:
                equal.append([first, second])
    return checked, equal


def measure(rows):
    counts = Counter(records=len(rows))
    cases = {}
    for row in rows:
        graph = SceneGraph.model_validate(row['graph'])
        n, equal = indistinguishable_pairs(graph)
        counts['node_instances'] += len(graph.nodes)
        counts['node_instances_with_attributes'] += sum(bool(node.attributes) for node in graph.nodes)
        counts['same_label_pairs'] += n
        counts['records_with_same_label_pairs'] += bool(n)
        counts['indistinguishable_pairs'] += len(equal)
        counts['records_with_indistinguishable_pairs'] += bool(equal)
        counts['indistinguishable_instances'] += len({instance for pair in equal for instance in pair})
        if equal:
            cases[row['id']] = equal
    return dict(counts=counts, indistinguishable_pairs_by_record=cases)


if __name__ == '__main__':
    data = json.loads((DESTINATION/'manifest.json').read_text())
    result = {name: measure(data[name]) for name in ('train','development')}
    result['method'] = ('Two nodes are in the same automorphism orbit if their individualized whole-graph codes match. '
                        'The same temporary audit-only color is applied in separate copies. '
                        'Coordinates are not used. Indistinguishable roles describe this partial annotation scope.')
    atomic_json(DESTINATION/'symmetry_audit.json', result)
    print(json.dumps({name: result[name]['counts'] for name in ('train', 'development')},indent=2))

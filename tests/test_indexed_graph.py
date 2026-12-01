import json

import pytest

from graphbind.graph_canonical import canonical_graph_json
from graphbind.indexed_graph import IndexedGraphFormat, indexed_graph_json
from graphbind.relational_autoencoder import relational_schema
from graphbind.schema import Edge, Node, SceneGraph


FORMAT = IndexedGraphFormat(relational_schema({
    'objects': ['person', 'cup'],
    'attributes': ['red', 'blue'],
    'predicates': ['holding', 'left of'],
}))


def test_indexed_graph_keeps_complete_positive_topology_and_excludes_metadata():
    graph = SceneGraph(nodes=[
        Node(id='alice', label='person', attributes=['red'], box=(0., .2, .3, .7)),
        Node(id='bob', label='person', attributes=['blue']),
        Node(id='mug', label='cup'),
        Node(id='spare', label='cup'),
    ], edges=[
        Edge(source='alice', predicate='holding', target='mug'),
        Edge(source='alice', predicate='left of', target='mug'),
        Edge(source='mug', predicate='left of', target='bob'),
        Edge(source='bob', predicate='holding', target='spare', status='uncertain'),
    ])
    wire = indexed_graph_json(graph)
    rebuilt = FORMAT.parse(wire)
    assert canonical_graph_json(rebuilt) == canonical_graph_json(graph)
    assert len(rebuilt.nodes) == 4 and len(rebuilt.edges) == 3
    assert all(n.box is None for n in rebuilt.nodes)
    renamed = {n.id: f'arbitrary_{i}' for i, n in enumerate(reversed(graph.nodes))}
    reordered = SceneGraph(nodes=[n.model_copy(update={'id': renamed[n.id]}) for n in reversed(graph.nodes)],
                           edges=[e.model_copy(update={'source': renamed[e.source], 'target': renamed[e.target]})
                                  for e in reversed(graph.edges)])
    assert indexed_graph_json(reordered) == wire
    assert FORMAT.parse('{"n":[],"e":[]}') == SceneGraph(nodes=[])


@pytest.mark.parametrize('row', [
    [0, 'holding', 2],
    [0, 'holding', -1],
    [0, 'holding', True],
    ['holding', 0, 1],
    [0, 'wearing', 1],
    [0, 'holding', 0],
])
def test_invalid_tuple_or_reference_is_rejected(row):
    with pytest.raises(ValueError):
        FORMAT.parse(json.dumps({'n': [['person', []], ['cup', []]], 'e': [row]}))


def test_declared_domains_are_checked_in_tuple_positions():
    with pytest.raises(ValueError, match='invalid label or attributes'):
        FORMAT.parse('{"n":[["person",["cup"]]],"e":[]}')
    with pytest.raises(ValueError, match='invalid label or attributes'):
        FORMAT.parse('{"n":[["blue",[]]],"e":[]}')

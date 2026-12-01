from experiments.prepare_natural_direction_pairs import horizontal_order_graph, reflect_graph
from experiments.probe_natural_direction_pairs import ordinal_features, signed_features
from graphbind.graph_canonical import canonical_graph_json
from graphbind.schema import Edge, Node, SceneGraph


def test_natural_direction_pair_preserves_inventory_and_inverts_signed_response():
    graph = SceneGraph(nodes=[
        Node(id='a', label='person', attributes=['red'], box=(.10,.2,.28,.7)),
        Node(id='b', label='person', attributes=['blue'], box=(.60,.2,.85,.7)),
        Node(id='cup', label='cup'),
    ], edges=[
        Edge(source='a', target='b', predicate='to the left of'),
        Edge(source='b', target='a', predicate='to the right of'),
        Edge(source='a', target='cup', predicate='holding'),
        Edge(source='b', target='cup', predicate='to the left of'),
        Edge(source='b', target='a', predicate='to the left of'),
    ])
    lateral = horizontal_order_graph(graph)
    reflected = reflect_graph(lateral)
    assert len(lateral.nodes) == 3 and len(lateral.edges) == 2
    assert all(n.box is None for n in lateral.nodes)
    assert canonical_graph_json(lateral, False) == canonical_graph_json(reflected, False)
    assert canonical_graph_json(lateral) != canonical_graph_json(reflected)
    assert reflect_graph(reflected) == lateral
    forward = signed_features(lateral, reflected)
    assert forward and signed_features(reflected, lateral) == {key:-value for key,value in forward.items()}

    ordinal = ordinal_features(lateral)
    assert ordinal[('attributed_rank','person',('red',))] < 0
    assert ordinal_features(reflected) == {key:-value for key,value in ordinal.items()}
    reordered = lateral.model_copy(update={'nodes':list(reversed(lateral.nodes)), 'edges':list(reversed(lateral.edges))})
    assert ordinal_features(reordered) == ordinal


def test_scene_anchors_are_symbolic_and_invert_under_reflection():
    from experiments.probe_natural_spatial_column_readout import column_features
    from experiments.probe_scene_anchored_direction import add_location_edges, explicit_scene_anchors

    annotated = SceneGraph(nodes=[
        Node(id='a', label='person', attributes=['red'], box=(.05,.2,.22,.7)),
        Node(id='b', label='person', attributes=['blue'], box=(.65,.2,.90,.7)),
        Node(id='c', label='cup'),
    ])
    bare = annotated.symbols_only()
    direct = add_location_edges(bare, annotated, reflected=False)
    mirror = add_location_edges(bare, annotated, reflected=True)
    assert all(n.box is None for n in direct.nodes + mirror.nodes)
    assert canonical_graph_json(direct, False) == canonical_graph_json(mirror, False)
    assert canonical_graph_json(direct) != canonical_graph_json(mirror)
    assert explicit_scene_anchors(direct) == {'a':-2/3,'b':2/3}
    x = column_features(direct,12,explicit_scene_anchors)
    y = column_features(mirror,12,explicit_scene_anchors)
    assert [{k:-v for k,v in row.items()} for row in x] == y

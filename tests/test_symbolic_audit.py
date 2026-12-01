from graphbind.schema import Edge, Node, SceneGraph
from graphbind.symbolic_audit import symbolic_alignment


def test_symbolic_audit_ignores_boxes_ids_and_node_order():
    target = SceneGraph(nodes=[Node(id='a', label='cat', box=(0., 0., .2, .2)), Node(id='b', label='dog')],
        edges=[Edge(source='a', target='b', predicate='to the left of')])
    pred = SceneGraph(nodes=[Node(id='y', label='dog'), Node(id='x', label='cat', box=(.8, .8, 1., 1.))],
        edges=[Edge(source='x', target='y', predicate='to the left of')])
    result = symbolic_alignment(pred, target)
    assert result['alignment_exact']
    assert result['counts']['matched_edges'] == 1
    assert result['counts']['matched_directional_edges_without_reverse'] == 1
    reversed_graph = pred.model_copy(update={'edges': [Edge(source='y', target='x', predicate='to the left of')]})
    assert symbolic_alignment(reversed_graph, target)['counts']['matched_edges'] == 0


def test_same_instance_must_support_all_its_relations():
    target = SceneGraph(nodes=[Node(id='a', label='giraffe'), Node(id='b', label='tree'), Node(id='c', label='leaf')],
        edges=[Edge(source='a', target='b', predicate='beside'), Edge(source='a', target='c', predicate='eating')])
    pred = SceneGraph(nodes=[Node(id='x', label='giraffe'), Node(id='y', label='giraffe'),
        Node(id='t', label='tree'), Node(id='l', label='leaf')],
        edges=[Edge(source='x', target='t', predicate='beside'), Edge(source='y', target='l', predicate='eating')])
    result = symbolic_alignment(pred, target)
    assert result['counts']['matched_edges'] == 1
    assert len(set(result['target_to_prediction'].values())) == len(result['target_to_prediction'])


def test_repeated_categories_keep_visible_properties_and_multiple_predicates():
    target = SceneGraph(nodes=[Node(id='a', label='giraffe', attributes=['red', 'tall']),
        Node(id='b', label='giraffe', attributes=['blue', 'short'])],
        edges=[Edge(source='a', target='b', predicate='to the left of'), Edge(source='a', target='b', predicate='beside')])
    pred = SceneGraph(nodes=[Node(id='x', label='giraffe', attributes=['red', 'tall']),
        Node(id='y', label='giraffe', attributes=['blue', 'short'])],
        edges=[Edge(source='y', target='x', predicate='to the left of'), Edge(source='x', target='y', predicate='beside')])
    result = symbolic_alignment(pred, target)
    assert result['counts']['matched_attributes'] == 4
    assert result['counts']['matched_edges'] == 1
    assert result['counts']['matched_spatial_edges'] == 0


def test_symbolic_symmetry_cannot_recover_arbitrary_physical_ids():
    target = SceneGraph(nodes=[Node(id='a', label='giraffe'), Node(id='b', label='giraffe')],
        edges=[Edge(source='a', target='b', predicate='to the left of')])
    pred = target.model_copy(update={'edges': [Edge(source='b', target='a', predicate='to the left of')]})
    assert symbolic_alignment(pred, target)['counts']['matched_edges'] == 1


def test_collapsed_or_saturated_graph_does_not_pass_identity_and_direction():
    target = SceneGraph(nodes=[Node(id='a', label='giraffe'), Node(id='b', label='giraffe')],
        edges=[Edge(source='a', target='b', predicate='to the left of')])
    collapsed = SceneGraph(nodes=[Node(id='x', label='giraffe')])
    assert symbolic_alignment(collapsed, target)['counts']['matched_label_nodes'] == 1
    saturated = SceneGraph(nodes=target.nodes, edges=[*target.edges,
        Edge(source='b', target='a', predicate='to the left of')])
    report = symbolic_alignment(saturated, target)['counts']
    assert report['matched_edges'] == 1
    assert report['matched_directional_edges_without_reverse'] == 0
    inverse_saturation = SceneGraph(nodes=target.nodes, edges=[*target.edges,
        Edge(source='a', target='b', predicate='to the right of')])
    assert symbolic_alignment(inverse_saturation, target)['counts']['matched_directional_edges_without_reverse'] == 0


def test_partial_annotations_and_approximate_search_preserve_all_records():
    target = SceneGraph(nodes=[Node(id=f't{i}', label='object') for i in range(30)],
        edges=[Edge(source='t0', target='t1', predicate='above')])
    pred = SceneGraph(nodes=[Node(id=f'p{i}', label='object') for i in range(32)],
        edges=[Edge(source='p3', target='p4', predicate='above'), Edge(source='p4', target='p5', predicate='beside')])
    before = target.model_dump()
    report = symbolic_alignment(pred, target, exact_limit=1)
    assert not report['alignment_exact']
    assert report['counts']['matched_label_nodes'] == 30
    assert report['counts']['predicted_nodes'] == 32
    assert target.model_dump() == before

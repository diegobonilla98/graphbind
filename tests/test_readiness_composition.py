import pytest

from experiments.prepare_relational_compositions import check_splits, scene
from experiments.probe_symbolic_instance_location import with_order_edges
from graphbind.graph_canonical import canonical_graph_json
from graphbind.schema import Edge, Node, SceneGraph


def test_composition_split_accepts_novel_whole_graphs_with_known_component_facts():
    def row(shirts, hat, holder, identity):
        return dict(graph=scene(shirts, hat, holder).model_dump(), source_group=identity,
                    provenance={'image_sha256': identity})

    splits = {
        'train': [row(('red','blue'), 0, 0, 'train1'), row(('blue','orange'), 0, 0, 'train2')],
        'seen_codes': [row(('red','blue'), 0, 0, 'seen1'), row(('blue','orange'), 0, 0, 'seen2')],
        'unseen_codes': [row(('red','blue'), 1, 0, 'unseen')],
    }
    assert check_splits(splits) == (2,2,1)
    splits['unseen_codes'] = [row(('red','blue'), 0, 0, 'overlap')]
    with pytest.raises(ValueError, match='Whole-graph holdout'):
        check_splits(splits)


def test_sparse_qualitative_order_preserves_inventory_and_directed_chain():
    graph = SceneGraph(nodes=[Node(id=str(i), label='person', box=[.3*i,.2,.3*i+.1,.8]) for i in range(3)])
    dense = with_order_edges(graph)
    sparse = with_order_edges(graph, sparse=True)
    assert canonical_graph_json(sparse, False) == canonical_graph_json(graph, False)
    assert dense.edges == [Edge(source='0', target='1', predicate='left of'),
                           Edge(source='0', target='2', predicate='left of'),
                           Edge(source='1', target='2', predicate='left of')]
    assert {(e.source,e.target) for e in sparse.edges} == {('0','1'),('1','2')}
    explicitly_absent = graph.model_copy(update={'edges':[Edge(source='1', target='0',
                                                                 predicate='right of', status='absent')]})
    assert Edge(source='0', target='1', predicate='left of') not in with_order_edges(explicitly_absent).edges


def test_kernel_activation_error_equals_explicit_feature_reconstruction():
    import torch

    from experiments.probe_psg_spatial_factors import errors, weights

    x = torch.tensor([[1.,2.],[3.,4.],[0.,3.],[1.,1.]], dtype=torch.float64)
    activation = torch.tensor([[1.,2.,3.],[2.,1.,4.],[3.,1.,1.],[5.,2.,4.]], dtype=torch.float64)
    train, dev = torch.arange(3), torch.tensor([3])
    coefficients = weights(x @ x.T, train, dev, .3)
    estimated = errors(coefficients, activation @ activation.T, train, dev)
    explicit = (coefficients @ activation[train] - activation[dev]).square().sum(1)
    torch.testing.assert_close(estimated, explicit)

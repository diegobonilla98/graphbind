from dataclasses import replace
import pytest
import torch
from graphbind.backbones import TokenBatch
from graphbind.autoencoder import ImageGraphAutoencoder, autoencoder_objective
from graphbind.discrete import discretize
from graphbind.losses import sample_graph_policy
from graphbind.parser import GraphParser
from graphbind.partial_pretraining import SymbolPrior, partial_objective
from graphbind.schema import Edge, Node, SceneGraph
from graphbind.symbolic_matching import partial_assignment


@pytest.mark.parametrize('kind', ['slots', 'spatial_order'])
def test_selected_predicate_scores_match_full_scores_and_gradients(tiny_config, vocabulary, kind):
    parser = GraphParser(12, replace(tiny_config, parser_kind=kind), vocabulary)
    h = torch.randn(1, 4, tiny_config.dim, requires_grad=True)
    boxes = torch.tensor([[[.1, .1, .2, .2], [.3, .3, .5, .5], [.6, .4, .9, .8], [.1, .7, .3, .9]]])
    indices = torch.tensor([3, 1])
    expected = parser.relation_rows(h, boxes, 0, 4, True)[..., indices]
    actual = parser.relation_rows(h, boxes, 0, 4, True, indices)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), h, retain_graph=True)[0],
        torch.autograd.grad(expected.sum(), h)[0])


def test_topology_binds_repeated_objects_with_one_consistent_assignment(tiny_config, vocabulary, monkeypatch):
    parser = GraphParser(12, replace(tiny_config, max_nodes=3), vocabulary)
    states, boxes = torch.zeros(1, 3, tiny_config.dim), torch.zeros(1, 3, 4)
    objects = torch.zeros(1, 3, len(vocabulary.objects))
    objects[0, :2, vocabulary.object_id('dog')] = 10
    objects[0, 2, vocabulary.object_id('cat')] = 10
    scores = torch.full((1, 3, 3, len(vocabulary.predicates)), -10.)
    scores[0, 1, 2, vocabulary.predicate_id('left of')] = 10
    monkeypatch.setattr(parser, 'relation_rows', lambda h, boxes, start, end, image, indices=None:
        scores[:, start:end] if indices is None else scores[:, start:end, :, indices])
    graph = SceneGraph(nodes=[Node(id='a', label='dog'), Node(id='b', label='dog'), Node(id='c', label='cat')],
        edges=[Edge(source='a', target='c', predicate='left of')])
    assigned = partial_assignment(parser, states, boxes, objects, torch.zeros(1, 3, 2), graph, vocabulary, 'symbolic', 2)
    mapping = dict(zip(assigned.target.tolist(), assigned.predicted.tolist()))
    assert mapping == {0: 1, 1: 0, 2: 2}


@pytest.mark.parametrize('checkpoint_rows', [False, True])
@pytest.mark.parametrize('kind', ['spatial_presence', 'spatial_order'])
def test_box_free_objective_ignores_annotation_boxes_and_retains_graph(tiny_config, vocabulary, graph, checkpoint_rows, kind):
    config = replace(tiny_config, parser_kind=kind, max_nodes=8)
    parser = GraphParser(12, config, vocabulary)
    batch = TokenBatch(torch.randn(1, 16, 12), torch.zeros(1, 16, dtype=torch.bool), torch.zeros(1, 12))
    partial = graph.model_copy(update={'nodes_complete': False})
    changed = partial.model_copy(update={'nodes': [n.model_copy(update={'box': (.01, .01, .99, .99)}) for n in partial.nodes]})
    before = partial.model_dump()
    first, metrics = partial_objective(parser, batch, partial, vocabulary, SymbolPrior(), 2, checkpoint_rows,
        matching_cost='symbolic', box_loss_weight=0.)
    second, _ = partial_objective(parser, batch, changed, vocabulary, SymbolPrior(), 2, checkpoint_rows,
        matching_cost='symbolic', box_loss_weight=0.)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    first.backward()
    assert parser.relation_head[-1].weight.grad.norm() > 0
    assert metrics['boxes'] == 0 and metrics['annotated_edges'] == 2
    assert partial.model_dump() == before


def test_spatial_order_is_antisymmetric_transitive_and_ignores_decoded_boxes(tiny_config, vocabulary):
    parser = GraphParser(12, replace(tiny_config, parser_kind='spatial_order'), vocabulary)
    h = torch.randn(1, 4, tiny_config.dim)
    boxes = torch.zeros(1, 4, 4)
    left, right = vocabulary.predicate_id('left of'), vocabulary.predicate_id('right of')
    scores = parser.relation_rows(h, boxes, 0, 4, True)
    changed = parser.relation_rows(h, torch.ones_like(boxes), 0, 4, True)
    torch.testing.assert_close(scores[..., [left, right]], changed[..., [left, right]], atol=0, rtol=0)
    torch.testing.assert_close(scores[0, :, :, left], -scores[0, :, :, left].T, atol=0, rtol=0)
    torch.testing.assert_close(scores[0, :, :, left], scores[0, :, :, right].T, atol=0, rtol=0)
    adjacency = scores[0, :, :, left] > 0
    for a in range(4):
        for b in range(4):
            for c in range(4):
                if adjacency[a, b] and adjacency[b, c]:
                    assert adjacency[a, c]


def test_sparse_unknown_prior_does_not_suppress_structured_order(tiny_config, vocabulary):
    parser = GraphParser(12, replace(tiny_config, parser_kind='spatial_order'), vocabulary)
    batch = TokenBatch(torch.randn(1, 16, 12), torch.zeros(1, 16, dtype=torch.bool), torch.zeros(1, 12))
    loss, _ = partial_objective(parser, batch, SceneGraph(nodes=[]), vocabulary, SymbolPrior(), 2,
        matching_cost='symbolic', box_loss_weight=0.)
    loss.backward()
    assert parser.order_head.weight.grad.abs().max() == 0


def test_independent_sampling_cannot_silently_break_spatial_order(tiny_config, vocabulary):
    parser = GraphParser(12, replace(tiny_config, parser_kind='spatial_order'), vocabulary)
    batch = TokenBatch(torch.randn(1, 16, 12), torch.zeros(1, 16, dtype=torch.bool), torch.zeros(1, 12))
    prediction = parser(batch, image=True)
    assert prediction.structured_order
    sampled, logp = sample_graph_policy(prediction)
    sampled.validate_discrete()
    assert torch.isfinite(logp).all()
    with pytest.raises(ValueError, match='correlated order'):
        discretize(prediction, 1., True, True)
    discretize(prediction, 1., False, False).validate_discrete()
    model = ImageGraphAutoencoder(replace(tiny_config, parser_kind='spatial_order'), vocabulary, 12)
    with pytest.raises(ValueError, match='correlated REINFORCE'):
        autoencoder_objective(model, {}, 'joint', torch.tensor(1.), estimator='straight_through')

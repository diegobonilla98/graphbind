from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace
import math
import pytest
import torch
from graphbind.autoencoder import ImageGraphAutoencoder, autoencoder_objective, parser_kl
from graphbind.discrete import GraphBatch
from graphbind.order_policy import plackett_luce_log_prob, sample_ordered_policy
from graphbind.parser import GraphPrediction


def test_order_likelihood_normalizes_and_is_permutation_equivariant():
    scores = torch.tensor([.8, -.2, 1.4], requires_grad=True)
    orders = [torch.tensor(x) for x in permutations(range(3))]
    values = torch.stack([plackett_luce_log_prob(scores, order) for order in orders])
    torch.testing.assert_close(values.exp().sum(), torch.tensor(1.))
    perm = torch.tensor([2, 0, 1])
    inverse = perm.argsort()
    torch.testing.assert_close(plackett_luce_log_prob(scores, orders[2]),
        plackett_luce_log_prob(scores[perm], inverse[orders[2]]))
    assert plackett_luce_log_prob(scores[:1], torch.tensor([0])) == 0
    assert plackett_luce_log_prob(scores[:0], torch.empty(0, dtype=torch.long)) == 0
    with pytest.raises(ValueError, match='each eligible node'):
        plackett_luce_log_prob(scores, torch.tensor([0, 0, 1]))


def test_order_kl_score_function_gradient_matches_exact_enumeration():
    scores = torch.tensor([.4, -.3], requires_grad=True)
    ref = torch.tensor([-.2, .6])
    orders = [torch.tensor([0, 1]), torch.tensor([1, 0])]
    logp = torch.stack([plackett_luce_log_prob(scores, p) for p in orders])
    logq = torch.stack([plackett_luce_log_prob(ref, p) for p in orders])
    exact = (logp.exp() * (logp - logq)).sum()
    expected = torch.autograd.grad(exact, scores, retain_graph=True)[0]
    surrogate = (logp.exp().detach() * (logp - logq).detach() * logp).sum()
    torch.testing.assert_close(torch.autograd.grad(surrogate, scores)[0], expected)


def test_sampled_graphs_match_pairwise_probability_and_keep_inverse_order():
    torch.manual_seed(9)
    batch, slots, predicates = 1200, 2, 5
    objects = torch.full((batch, slots, 3), -100.)
    objects[..., 1] = 0
    scores = torch.zeros(batch, slots, 2)
    scores[:, 0, 0] = math.log(4.)
    prediction = GraphPrediction(objects, torch.zeros(batch, slots, 2), torch.zeros(batch, slots, slots, predicates),
        torch.zeros(batch, slots, 4), structured_order=True, order_scores=scores,
        order_axes=torch.tensor([0, 0, 1, 1, -1]), order_signs=torch.tensor([1., -1., 1., -1., 0.]))
    graph, logp, ratio = sample_ordered_policy(prediction, prediction)
    graph.validate_discrete()
    assert float(graph.relations[:, 0, 1, 0].mean()) == pytest.approx(.8, abs=.04)
    torch.testing.assert_close(graph.relations[..., 0], graph.relations[..., 1].transpose(1, 2), atol=0, rtol=0)
    assert not (graph.relations[..., 0] * graph.relations[..., 1]).any()
    assert torch.isfinite(logp).all() and not ratio.any()
    reference = replace(prediction, order_scores=scores.clone())
    reference.order_scores[:, 0, 0] = -math.log(4.)
    _, _, changed_ratio = sample_ordered_policy(prediction, reference)
    assert (changed_ratio < 0).any()
    assert float(changed_ratio.mean()) == pytest.approx(.6 * math.log(4.), abs=.12)


def test_correlated_joint_objective_has_actor_decoder_gradients_and_strict_boundary(tiny_config, vocabulary):
    torch.manual_seed(16)
    config = replace(tiny_config, parser_kind='spatial_order', spatial_order_scale=1.)
    model = ImageGraphAutoencoder(config, vocabulary, 12)
    model.parser.presence_head.bias.data.fill_(5.)
    model.anchor_parser()
    batch = {'tokens': torch.randn(1, 16, 12), 'padding': torch.zeros(1, 16, dtype=torch.bool),
        'target': torch.randn(1, 12), 'examples': [SimpleNamespace(graph=None)]}
    loss, metrics = autoencoder_objective(model, batch, 'joint', torch.tensor(1.), graph_weight=0., samples=4)
    loss.backward()
    assert model.parser.order_head.weight.grad.norm() > 0
    assert model.reconstructor.weight.grad.norm() > 0
    assert metrics['reference_order_kl_mc'] == 0
    prediction = model.predict(batch['tokens'], batch['padding'])
    with pytest.raises(ValueError, match='sampled correlated-order'):
        parser_kl(prediction, prediction)
    graph, _, _ = sample_ordered_policy(prediction)
    left = graph.relations[..., vocabulary.predicate_id('left of')]
    assert torch.all((left @ left > 0) <= left.bool())
    restored = GraphBatch.from_graphs(graph.to_graphs(vocabulary), vocabulary, config.max_nodes)
    with torch.no_grad():
        torch.testing.assert_close(model.decode_graph(graph), model.decode_graph(restored), atol=2e-6, rtol=0)
        torch.testing.assert_close(model.decode_graph(graph), model.decode_graph(graph.permute(torch.arange(3, -1, -1))), atol=2e-6, rtol=0)


def test_empty_and_single_active_node_have_no_order_action():
    objects = torch.full((2, 3, 3), -100.)
    objects[..., 0] = 0
    objects[1, 0, 0], objects[1, 0, 1] = -100, 0
    prediction = GraphPrediction(objects, torch.zeros(2, 3, 2), torch.zeros(2, 3, 3, 2), torch.zeros(2, 3, 4),
        structured_order=True, order_scores=torch.randn(2, 3, 2),
        order_axes=torch.tensor([0, 0]), order_signs=torch.tensor([1., -1.]))
    graph, logp, ratio = sample_ordered_policy(prediction, prediction)
    graph.validate_discrete()
    assert graph.active.sum(1).tolist() == [0., 1.]
    assert not graph.relations.any() and not ratio.any()
    assert torch.isfinite(logp).all()

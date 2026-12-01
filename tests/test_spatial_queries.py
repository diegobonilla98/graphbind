from dataclasses import replace
import pytest
import torch
from graphbind.autoencoder import ImageGraphAutoencoder
from graphbind.backbones import TokenBatch
from graphbind.discrete import GraphBatch, discretize, hard_object_ids
from graphbind.losses import sample_graph_policy
from graphbind.matching import match_graph
from graphbind.parser import GraphParser, GraphPrediction
from graphbind.partial_pretraining import SymbolPrior, partial_objective
from graphbind.schema import Node, SceneGraph
from graphbind.spatial_queries import reference_boxes, reference_pool, refine_reference_boxes
import torch.nn.functional as F


def test_reference_pool_reads_different_image_locations():
    y, x = torch.meshgrid(torch.arange(8), torch.arange(8), indexing='ij')
    tokens = torch.stack([x, y], -1).reshape(1, 64, 2).float()
    refs = torch.tensor([[.2, .25, .1, .1], [.8, .75, .1, .1]])
    values = reference_pool(tokens, refs)
    assert values[0, 0, 0] < values[0, 1, 0] and values[0, 0, 1] < values[0, 1, 1]
    with pytest.raises(ValueError, match='patch grid'):
        reference_pool(tokens[:, :1], refs)
    assert reference_boxes(703).shape == (703, 4)


def test_fixed_pool_matrix_matches_bilinear_sampling_values_and_gradients():
    tokens = torch.randn(1, 64, 3, requires_grad=True)
    refs = torch.tensor([[.02, .95, .8, .5], [.6, .4, .2, .3]])
    offsets = torch.tensor([[x, y] for x in [-.4, 0., .4] for y in [-.4, 0., .4]])
    grid = ((refs[:, None, :2] + offsets[None] * refs[:, None, 2:]) * 2 - 1)[None]
    expected = F.grid_sample(tokens.transpose(1, 2).reshape(1, 3, 8, 8), grid,
        mode='bilinear', padding_mode='border', align_corners=False).mean(-1).transpose(1, 2)
    pooled = reference_pool(tokens, refs)
    torch.testing.assert_close(pooled, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(pooled.square().sum(), tokens, retain_graph=True)[0],
        torch.autograd.grad(expected.square().sum(), tokens)[0], atol=1e-6, rtol=1e-6)


def test_spatial_parser_is_image_conditioned_and_starts_at_explicit_references(tiny_config, vocabulary):
    config = replace(tiny_config, parser_kind='spatial_anchors', max_nodes=16)
    parser = GraphParser(12, config, vocabulary)
    first = TokenBatch(torch.randn(1, 64, 12), torch.zeros(1, 64, dtype=torch.bool), torch.zeros(1, 12))
    second = TokenBatch(torch.randn(1, 64, 12), first.padding, first.pooled)
    h, boxes = parser.encode_states(first)
    changed, _ = parser.encode_states(second)
    assert not torch.allclose(h, changed)
    torch.testing.assert_close(boxes, refine_reference_boxes(parser.references[None], torch.zeros_like(boxes)))
    assert not parser.queries.requires_grad
    with pytest.raises(ValueError, match='not a text parser'):
        parser(first, image=False)


def test_bounded_matching_cost_does_not_override_precise_geometry(vocabulary):
    objects = torch.zeros(1, 2, len(vocabulary.objects))
    objects[0, 0, 2] = 15
    objects[0, 1, 2], objects[0, 1, 3] = -20, 20
    prediction = GraphPrediction(objects, torch.zeros(1, 2, 2), torch.zeros(1, 2, 2, 4),
        torch.tensor([[[0., 0., .1, .1], [.7, .7, .9, .9]]]))
    graph = SceneGraph(nodes=[Node(id='a', label='dog', box=(.7, .7, .9, .9))])
    assert match_graph(prediction, 0, graph, vocabulary, True, 0, 'legacy').predicted.tolist() == [0]
    assert match_graph(prediction, 0, graph, vocabulary, True, 0, 'detr').predicted.tolist() == [1]


@pytest.mark.parametrize('kind', ['spatial_anchors', 'spatial_presence', 'spatial_order'])
def test_spatial_pretraining_retains_graph_and_has_visual_box_gradients(tiny_config, vocabulary, graph, kind):
    config = replace(tiny_config, parser_kind=kind, max_nodes=16)
    model = ImageGraphAutoencoder(config, vocabulary, 12)
    inputs = torch.randn(1, 64, 12)
    padding = torch.zeros(1, 64, dtype=torch.bool)
    partial = graph.model_copy(update={'nodes_complete': False})
    before = partial.model_dump()
    batch = TokenBatch(inputs, padding, inputs[:, 0])
    loss, metrics = partial_objective(model.parser, batch, partial, vocabulary, SymbolPrior(), 4, True, 'detr', 'detr')
    loss.backward()
    assert model.parser.input_projection.weight.grad.norm() > 0
    assert model.parser.box_head[-1].weight.grad.norm() > 0
    if kind in {'spatial_presence', 'spatial_order'}:
        assert model.parser.presence_head.weight.grad.norm() > 0
        with torch.no_grad():
            states, _ = model.parser.encode_states(batch)
            logits, presence = model.parser.classify(states)
            torch.testing.assert_close(logits.softmax(-1)[..., 1:].sum(-1), presence.sigmoid())
    assert metrics['annotated_nodes'] == 2 and metrics['annotated_edges'] == 2
    assert partial.model_dump() == before
    model.eval()
    model.parser.object_head.bias.data[0] = -20
    if kind in {'spatial_presence', 'spatial_order'}:
        model.parser.presence_head.bias.data.fill_(10)
    with torch.no_grad():
        result = model(inputs, padding)
        restored = GraphBatch.from_graphs(result.graph.to_graphs(vocabulary), vocabulary, config.max_nodes)
        torch.testing.assert_close(result.features, model.decode_graph(restored), atol=2e-6, rtol=0)
        torch.testing.assert_close(result.features, model.decode_graph(result.graph.permute(torch.arange(15, -1, -1))), atol=2e-6, rtol=0)


def test_presence_is_not_erased_by_category_entropy_and_sampling_agrees():
    presence = torch.full((4096, 1), torch.logit(torch.tensor(.9)))
    objects = torch.cat([torch.full((4096, 1, 1), .1).log(), torch.full((4096, 1, 100), .9 / 100).log()], -1)
    prediction = GraphPrediction(objects, torch.zeros(4096, 1, 2), torch.zeros(4096, 1, 1, 3), torch.zeros(4096, 1, 4), presence)
    assert not objects.argmax(-1).any()
    assert hard_object_ids(objects, presence).bool().all()
    hard = discretize(prediction, 1., False, False)
    hard.validate_discrete()
    assert hard.active.all()
    sampled, _ = sample_graph_policy(prediction)
    assert float(sampled.active.mean()) == pytest.approx(.9, abs=.025)

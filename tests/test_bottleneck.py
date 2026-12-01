import torch
import torch.nn.functional as F
from graphbind.discrete import GraphBatch, binary, categorical
from graphbind.graph_encoder import DirectedGraphEncoder
from graphbind.model import GraphBind
from graphbind.evaluation import bottleneck_audit
from graphbind.losses import multipositive_infonce, reinforce_contrastive, sample_graph_policy


def test_forward_is_exactly_discrete_and_backward_exists():
    torch.manual_seed(1)
    x = torch.randn(3, 4, 7, requires_grad=True)
    c = categorical(x, 0.7, True, False)
    b = binary(x, 0.7, True, False)
    assert torch.all((c == 0) | (c == 1))
    assert torch.all((b == 0) | (b == 1))
    ((c + b) * torch.randn_like(x)).sum().backward()
    assert x.grad.abs().sum() > 0


def test_permutation_and_json_roundtrip(vocabulary, graph, tiny_config):
    torch.manual_seed(2)
    model = GraphBind(tiny_config, vocabulary).eval()
    batch = GraphBatch.from_graphs([graph], vocabulary, tiny_config.max_nodes)
    result = bottleneck_audit(model, batch)
    assert result["json_roundtrip_max_abs_error"] < 2e-6
    assert result["permutation_max_abs_error"] < 2e-6


def test_directed_edges_are_not_ignored(vocabulary, graph, tiny_config):
    torch.manual_seed(3)
    encoder = DirectedGraphEncoder(tiny_config, vocabulary).eval()
    first = GraphBatch.from_graphs([graph], vocabulary, tiny_config.max_nodes)
    reversed_graph = graph.model_copy(deep=True)
    for edge in reversed_graph.edges:
        edge.source, edge.target = edge.target, edge.source
    second = GraphBatch.from_graphs([reversed_graph], vocabulary, tiny_config.max_nodes)
    assert not torch.allclose(encoder(first), encoder(second), atol=1e-5)


def test_metadata_and_boxes_cannot_cross_bottleneck(vocabulary, graph, tiny_config):
    first = GraphBatch.from_graphs([graph], vocabulary, tiny_config.max_nodes)
    altered = graph.model_copy(deep=True)
    for node in altered.nodes:
        node.box = (0.02, 0.03, 0.97, 0.99)
        node.attributes_complete = not node.attributes_complete
    altered.nodes_complete = False
    second = GraphBatch.from_graphs([altered], vocabulary, tiny_config.max_nodes)
    assert torch.equal(first.objects, second.objects)
    assert torch.equal(first.attributes, second.attributes)
    assert torch.equal(first.relations, second.relations)


def test_multilabel_relations_and_padding(vocabulary, graph):
    batch = GraphBatch.from_graphs([graph], vocabulary, 5)
    batch.validate_discrete()
    assert batch.relations[0, 0, 1].sum() == 2
    assert len(batch.to_graphs(vocabulary)[0].nodes) == 2
    assert len(batch.to_graphs(vocabulary)[0].edges) == 2


def test_empty_graph_is_finite(vocabulary, tiny_config):
    from graphbind.schema import SceneGraph
    encoder = DirectedGraphEncoder(tiny_config, vocabulary)
    batch = GraphBatch.from_graphs([SceneGraph(nodes=[])], vocabulary, 4)
    embedding = encoder(batch)
    assert torch.isfinite(embedding).all()
    assert torch.allclose(embedding.norm(dim=-1), torch.ones(1), atol=1e-6)


def test_contrastive_gradient_reaches_both_parsers(vocabulary, tiny_config):
    torch.manual_seed(4)
    tiny_config.stochastic_bottleneck = True
    model = GraphBind(tiny_config, vocabulary).train()
    image = model.encode_image({"pixel_values": torch.randn(6, 3, 64, 64)})
    text = model.encode_text(model.backbone.prepare_text(["dog chasing cat", "cat chasing dog", "dog near grass", "red dog", "blue cat", "grass below dog"]))
    image.graph.validate_discrete()
    text.graph.validate_discrete()
    loss = multipositive_infonce(image.embedding, text.embedding, list("abcdef"), model.logit_scale)
    loss.backward()
    for parser in [model.image_parser, model.text_parser]:
        assert parser.object_head.weight.grad is not None
        assert parser.object_head.weight.grad.abs().sum() > 0
        assert parser.relation_head[-1].weight.grad.abs().sum() > 0


def test_policy_sampling_and_score_function(vocabulary, tiny_config):
    torch.manual_seed(5)
    model = GraphBind(tiny_config, vocabulary)
    image = model.encode_image({"pixel_values": torch.randn(3, 3, 64, 64)})
    text = model.encode_text(model.backbone.prepare_text(["dog", "cat", "grass"]))
    sampled, logp = sample_graph_policy(image.prediction)
    sampled.validate_discrete()
    assert torch.isfinite(logp).all()
    loss, cost = reinforce_contrastive(image.prediction, text.prediction, model.graph_encoder, ["a", "b", "c"], model.logit_scale, samples=4)
    assert torch.isfinite(loss) and cost >= 0
    loss.backward()
    assert model.image_parser.object_head.weight.grad.abs().sum() > 0
    assert model.text_parser.object_head.weight.grad.abs().sum() > 0


def test_actual_image_and_text_outputs_factor_through_json(vocabulary, tiny_config):
    torch.manual_seed(25)
    model = GraphBind(tiny_config, vocabulary).eval()
    with torch.no_grad():
        image = model.encode_image({"pixel_values": torch.randn(2, 3, 64, 64)})
        text = model.encode_text(model.backbone.prepare_text(["A dog chases a cat", "A cat chases a dog"]))
    for encoding in [image, text]:
        metrics = bottleneck_audit(model, encoding.graph, encoding.embedding)
        assert metrics["end_to_end_roundtrip_max_abs_error"] < 2e-6

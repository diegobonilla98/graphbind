from copy import deepcopy
import hashlib
import pytest
import torch
from types import SimpleNamespace
from graphbind.region_autoencoder import RegionParser, PretrainedGraphReconstructor, nnpu_risk, population_pu_risk, region_supervision, decode_region_graph
from graphbind.region_features import region_coordinates
from graphbind.region_pretraining_data import pack_fact_tokens
from graphbind.region_training import estimate_pu_priors, joint_region_objective, load_region_checkpoint, save_region_checkpoint
from graphbind.schema import Node, SceneGraph


def fixtures(vocabulary):
    generator = torch.Generator().manual_seed(42)
    semantics = {k: torch.nn.functional.normalize(torch.randn(len(getattr(vocabulary, k)), 16, generator=generator), dim=-1)
        for k in ['objects', 'attributes', 'predicates']}
    weights = torch.randn(3, len(vocabulary.objects), 256, generator=generator) * .01
    biases = torch.zeros(3, len(vocabulary.objects))
    return RegionParser(vocabulary, weights, biases, semantics, 16).eval(), semantics


def facts(texts):
    return torch.stack([torch.randn(16, generator=torch.Generator().manual_seed(int(hashlib.sha256(s.encode()).hexdigest()[:8], 16))) for s in texts])


def test_pretrained_native_classifier_is_preserved_and_inventory_is_variable(vocabulary):
    parser, _ = fixtures(vocabulary)
    features, boxes = torch.randn(5, 768), torch.rand(5, 4)
    predicted = parser(features, boxes)
    expected = (torch.einsum('nsd,scd->nsc', features.reshape(5, 3, 256), parser.native_weight)
        + parser.native_bias).logsumexp(1) - torch.tensor(3.).log()
    torch.testing.assert_close(predicted.objects[:, 1:], expected[:, 1:])
    assert (predicted.objects[:, 0] == -1e4).all()
    permutation = torch.tensor([3, 0, 4, 1, 2])
    reordered = parser(features[permutation], boxes[permutation])
    torch.testing.assert_close(reordered.objects, predicted.objects[permutation], atol=1e-6, rtol=1e-5)
    graph, _ = decode_region_graph(parser, predicted, chunk_pairs=3)
    assert len(graph.nodes) == 5
    assert all(e.source != e.target for e in graph.edges)
    ids = torch.full((5,), vocabulary.object_id('dog'), dtype=torch.long)
    confidence = torch.full((5,), .99)
    anchored = parser(features, boxes, (ids, confidence))
    assert (anchored.objects.argmax(-1) == vocabulary.object_id('dog')).all()


def test_nnpu_uses_unlabeled_mixture_without_creating_binary_targets():
    positive = torch.tensor([.2, .9], requires_grad=True)
    unlabeled = torch.tensor([-.8, .4, 1.], requires_grad=True)
    risk = nnpu_risk(positive, unlabeled, torch.tensor(.3))
    expected = .3 * torch.nn.functional.softplus(-positive).mean() + (
        torch.nn.functional.softplus(unlabeled).mean() - .3 * torch.nn.functional.softplus(positive).mean()).clamp_min(0)
    torch.testing.assert_close(risk, expected)
    risk.backward()
    assert torch.isfinite(positive.grad).all() and torch.isfinite(unlabeled.grad).all()
    with pytest.raises(ValueError, match='strictly between'):
        nnpu_risk(positive, unlabeled, torch.tensor(0.))


def test_population_pu_includes_images_without_positive_annotations():
    logits = torch.tensor([-.8, .4, 1., -.2], requires_grad=True)
    positive = logits[1:2]
    prior = torch.tensor([.25])
    risk = population_pu_risk(positive, torch.tensor([0]), logits[:, None], prior, 4, torch.ones(1), torch.ones(1, dtype=torch.bool))
    torch.testing.assert_close(risk, nnpu_risk(positive, logits, prior[0]) / prior[0])
    no_labels = population_pu_risk(logits[:0], torch.empty(0, dtype=torch.long), logits[:, None], prior, 4, torch.ones(1), torch.ones(1, dtype=torch.bool))
    assert torch.isfinite(no_labels) and no_labels > 0


def test_missing_positive_mass_cannot_degenerate_to_unlabeled_negative_bce():
    logits = torch.tensor([-.8, .4, 1., -.2])
    observed = logits[1:2]
    prevalence = torch.tensor([.5])
    risk = population_pu_risk(observed, torch.tensor([0]), logits[:, None], prevalence, 4, torch.tensor([2.]), torch.tensor([True]))
    torch.testing.assert_close(risk, nnpu_risk(observed, logits, prevalence[0]) / prevalence[0])
    false_complete = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1., 0., 0.])) / prevalence[0]
    assert not torch.isclose(risk, false_complete)
    with pytest.raises(ValueError, match='implicitly treat unlabeled'):
        estimate_pu_priors([], None, 1.)


def test_region_partial_training_keeps_graph_and_all_supplied_edges(vocabulary, graph):
    parser, _ = fixtures(vocabulary)
    prediction = parser(torch.randn(7, 768), torch.rand(7, 4))
    before = graph.model_dump_json()
    priors = {'attributes': torch.full((len(vocabulary.attributes),), .1),
        'predicates': torch.full((len(vocabulary.predicates),), .05)}
    assignment = {n.id: i for i, n in enumerate(graph.nodes)}
    loss, metrics = region_supervision(parser, prediction, graph, assignment, priors, 16)
    loss.backward()
    assert graph.model_dump_json() == before
    assert metrics['supervised_edges'] == len([e for e in graph.edges if e.status == 'present'])
    assert metrics['inventory_nodes'] == 7 and metrics['truncated_nodes'] == 0
    assert parser.object_residual.weight.grad.norm() > 0


def test_native_retention_regularizes_unmatched_regions_without_changing_annotations(vocabulary, graph):
    parser, _ = fixtures(vocabulary)
    parser.native_retention_weight = .1
    with torch.no_grad():
        parser.object_residual.bias[vocabulary.object_id('dog')] += 5
    prediction = parser(torch.randn(7, 768), torch.rand(7, 4))
    priors = {'attributes': torch.full((len(vocabulary.attributes),), .1), 'predicates': torch.full((len(vocabulary.predicates),), .05)}
    before = graph.model_dump_json()
    loss, metrics = region_supervision(parser, prediction, graph, {n.id: i for i, n in enumerate(graph.nodes)}, priors, 8)
    loss.backward()
    assert metrics['native_unmatched_object_kl'] > 0
    assert graph.model_dump_json() == before
    assert metrics['supervised_nodes'] == len(graph.nodes)


def test_partial_risk_population_stays_in_supplied_instance_scope(monkeypatch, vocabulary, graph):
    parser, _ = fixtures(vocabulary)
    parser.pu_population_scope = 'source_instances'
    prediction = parser(torch.randn(7, 768), torch.rand(7, 4))
    assignment = {n.id: i * 2 + 1 for i, n in enumerate(graph.nodes)}
    observed_pairs = []
    original = parser.edges
    def record_pairs(prediction, pairs):
        observed_pairs.extend(pairs.flatten().tolist())
        return original(prediction, pairs)
    monkeypatch.setattr(parser, 'edges', record_pairs)
    priors = {'attributes': torch.full((len(vocabulary.attributes),), .1), 'predicates': torch.full((len(vocabulary.predicates),), .05)}
    loss, _ = region_supervision(parser, prediction, graph, assignment, priors, 32)
    loss.backward()
    assert observed_pairs and set(observed_pairs) <= set(assignment.values())


def test_empty_annotations_remain_unlabeled_with_native_retention(vocabulary):
    parser, _ = fixtures(vocabulary)
    parser.pu_population_scope = 'source_instances'
    parser.native_retention_weight = .1
    with torch.no_grad():
        parser.object_residual.bias[vocabulary.object_id('dog')] += 5
    prediction = parser(torch.randn(7, 768), torch.rand(7, 4))
    priors = {'attributes': torch.full((len(vocabulary.attributes),), .1), 'predicates': torch.full((len(vocabulary.predicates),), .05)}
    loss, metrics = region_supervision(parser, prediction, SceneGraph(nodes=[]), {}, priors, 16)
    loss.backward()
    assert metrics['supervised_nodes'] == metrics['supervised_edges'] == 0
    assert metrics['attribute_pu_risk'] == metrics['relation_pu_risk'] == 0
    assert metrics['native_unmatched_object_kl'] > 0


@pytest.mark.parametrize('fact_mode', ['literal_contextual', 'factorized_cached'])
def test_pretrained_fact_decoder_has_strict_invariance_and_direction_sensitivity(vocabulary, graph, fact_mode):
    _, semantics = fixtures(vocabulary)
    model = PretrainedGraphReconstructor(vocabulary, semantics, 16, fact_mode).eval()
    original = model(graph, facts)
    permuted = graph.model_copy(update={'nodes': list(reversed(graph.nodes)),
        'edges': list(reversed(graph.edges))})
    renamed = {n.id: f'changed_{i}' for i, n in enumerate(graph.nodes)}
    changed = SceneGraph(nodes=[n.model_copy(update={'id': renamed[n.id], 'box': None}) for n in permuted.nodes],
        edges=[e.model_copy(update={'source': renamed[e.source], 'target': renamed[e.target]}) for e in permuted.edges])
    torch.testing.assert_close(original, model(changed, facts), atol=1e-6, rtol=0)
    torch.testing.assert_close(original, model(SceneGraph.model_validate_json(graph.model_dump_json()), facts), atol=0, rtol=0)
    reverse = graph.model_copy(update={'edges': [e.model_copy(update={'source': e.target, 'target': e.source}) for e in graph.edges]})
    assert not torch.allclose(original, model(reverse, facts))
    original.square().mean().backward()
    assert model.semantic_readout.weight.grad.norm() > 0


def test_letterbox_coordinates_match_square_and_rectangular_pixels():
    boxes = torch.tensor([[0., 0., 1., 1.]])
    torch.testing.assert_close(region_coordinates(boxes, 640, 320, 640), torch.tensor([[0., 160., 640., 480.]]))
    torch.testing.assert_close(region_coordinates(boxes, 320, 640, 640), torch.tensor([[160., 0., 480., 640.]]))
    assert region_coordinates(torch.empty(0, 4), 640, 320, 640).shape == (0, 4)


@pytest.mark.parametrize('chunks', [[[7, 8, 1], [9, 1]], [list(range(64))], [[9, 1], list(range(64))]])
def test_fact_packing_preserves_every_valid_token_and_original_pool_position(chunks):
    data, mask, positions = pack_fact_tokens(chunks, 64, 1, 'cpu')
    assert int(positions[0, -1]) == 63
    for row, ids in enumerate(chunks):
        expected = torch.tensor(ids + [1] * (64 - len(ids)))
        torch.testing.assert_close(data[row], expected[positions[0]])
        assert data[row][mask[row].bool()].tolist() == ids
        assert positions[0][mask[row].bool()].tolist() == list(range(len(ids)))


def test_sparse_graph_reconstructor_keeps_inventory_beyond_old_slot_capacity(vocabulary):
    _, semantics = fixtures(vocabulary)
    model = PretrainedGraphReconstructor(vocabulary, semantics, 16)
    graph = SceneGraph(nodes=[Node(id=f'x{i}', label='dog') for i in range(705)])
    assert model(graph, facts).shape == (16,)
    with torch.no_grad():
        model.count_readout.weight.fill_(.1)
    assert not torch.equal(model(graph, facts), model(graph.model_copy(update={'nodes': graph.nodes[:-1]}), facts))


def test_region_checkpoint_roundtrip_validates_ontology_and_target(tmp_path, vocabulary, graph):
    parser, semantics = fixtures(vocabulary)
    decoder = PretrainedGraphReconstructor(vocabulary, semantics, 16)
    optimizer = torch.optim.AdamW([*parser.parameters(), *decoder.parameters()])
    (tmp_path / 'native_classifier.pt').write_bytes(b'test classifier artifact')
    (tmp_path / 'semantics.pt').write_bytes(b'test semantic artifact')
    path = tmp_path / 'checkpoint.pt'
    settings = {'dim': 16, 'siglip_revision': 'resolved-test-revision', 'output_dir': str(tmp_path)}
    save_region_checkpoint(path, parser, decoder, optimizer, settings, 'test', 'initial', 0, [], 0.)
    restored_parser, restored_decoder, payload = load_region_checkpoint(path)
    for key, value in parser.state_dict().items():
        torch.testing.assert_close(restored_parser.state_dict()[key], value, atol=0, rtol=0)
    torch.testing.assert_close(decoder(graph, facts), restored_decoder(graph, facts), atol=0, rtol=0)
    payload['vocabulary_checksum'] = 'wrong'
    torch.save(payload, path)
    with pytest.raises(ValueError, match='ontology checksum'):
        load_region_checkpoint(path)


def test_reconstruction_reward_alone_updates_region_policy(vocabulary, graph):
    torch.manual_seed(19)
    parser, semantics = fixtures(vocabulary)
    decoder = PretrainedGraphReconstructor(vocabulary, semantics, 16)
    reference = deepcopy(parser).requires_grad_(False).eval()
    row = {'training_features': torch.randn(4, 768), 'training_boxes': torch.rand(4, 4), 'regions': [],
        'assignment': {n.id: i for i, n in enumerate(graph.nodes)}, 'target': torch.randn(16),
        'example': SimpleNamespace(graph=graph, provenance={'dataset': 'test'})}
    priors = {'training_proposals': {'test': {'attributes': torch.full((len(vocabulary.attributes),), .1),
        'predicates': torch.full((len(vocabulary.predicates),), .05)}}}
    settings = {'unlabeled_pairs': 8, 'joint_samples': 2, 'chunk_pairs': 8,
        'continued_graph_weight': 0., 'reference_kl_weight': 0.}
    loss, metrics = joint_region_objective(parser, decoder, reference, row, facts, torch.tensor(1.), priors, settings)
    loss.backward()
    assert parser.object_residual.weight.grad.norm() > 0
    assert decoder.semantic_readout.weight.grad.norm() > 0

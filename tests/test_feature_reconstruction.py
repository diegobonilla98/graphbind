import pytest
import torch
from dataclasses import asdict
from graphbind.discrete import GraphBatch
from graphbind.feature_reconstruction import GraphFeatureDecoder, load_graph_feature_decoder, reconstruction_target
from graphbind.schema import SceneGraph
from graphbind.readout_initialization import initialize_ridge_readout


def test_spatial_targets_keep_layout_without_changing_pooled_contract():
    tokens = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    pooled = torch.tensor([.2, .8])
    mirrored = tokens.reshape(2, 2, 2).flip(1).reshape(4, 2)
    torch.testing.assert_close(reconstruction_target(tokens, pooled), reconstruction_target(mirrored, pooled))
    assert not torch.equal(reconstruction_target(tokens, pooled, 'spatial', 2), reconstruction_target(mirrored, pooled, 'spatial', 2))
    assert reconstruction_target(tokens, pooled, 'spatial', 2).shape == (8,)
    with pytest.raises(ValueError, match='complete square'):
        reconstruction_target(tokens[:3], pooled, 'spatial', 2)


def test_graph_feature_reconstruction_is_strict_and_role_sensitive(tiny_config, vocabulary, graph):
    torch.manual_seed(21)
    model = GraphFeatureDecoder(tiny_config, vocabulary, torch.zeros(17), torch.tensor(1.)).eval()
    torch.nn.init.normal_(model.reconstructor.weight)
    original = GraphBatch.from_graphs([graph], vocabulary, 4)
    changed_boxes = graph.model_copy(update={'nodes': [n.model_copy(update={'box': None}) for n in graph.nodes]})
    restored = GraphBatch.from_graphs([SceneGraph.model_validate_json(changed_boxes.model_dump_json())], vocabulary, 4)
    reverse = graph.model_copy(update={'edges': [e.model_copy(update={'source': e.target, 'target': e.source}) for e in graph.edges]})
    with torch.no_grad():
        a = model(original)
        torch.testing.assert_close(a, model(restored), atol=2e-6, rtol=0)
        torch.testing.assert_close(a, model(original.permute(torch.arange(3, -1, -1))), atol=2e-6, rtol=0)
        assert not torch.allclose(a, model(GraphBatch.from_graphs([reverse], vocabulary, 4)), atol=1e-5, rtol=0)


def test_readout_warm_start_learns_nonconstant_mapping_using_training_families_only():
    torch.manual_seed(44)
    features = torch.randn(24, 4)
    targets = features @ torch.randn(4, 9) + torch.randn(9)
    weight, bias, report = initialize_ridge_readout(features, targets, [f'family_{i // 2}' for i in range(24)])
    assert report['initial_training_fve'] > .95
    assert (features @ weight.T + bias - targets).square().mean() < .02
    with pytest.raises(ValueError, match='two training-family folds'):
        initialize_ridge_readout(features, targets, ['same_family'] * 24)


def test_standalone_decoder_requires_complete_compatible_target_contract(tmp_path, tiny_config, vocabulary, graph):
    model = GraphFeatureDecoder(tiny_config, vocabulary, torch.zeros(17), torch.tensor(1.)).eval()
    torch.nn.init.normal_(model.reconstructor.weight)
    payload = {'format': 'graph_feature_decoder_v2', 'vocabulary': asdict(vocabulary),
        'vocabulary_checksum': vocabulary.fingerprint(), 'model': model.state_dict(),
        'feature_identity': {'revision': 'resolved-test-revision'},
        'settings': {'model': asdict(tiny_config), 'label_initialization': 'frozen_siglip_text'},
        'target_contract': {'kind': 'pooled', 'grid_size': 1, 'channels': 17,
            'normalization': 'l2_per_feature_vector', 'graph_input': 'full'}}
    checkpoint = tmp_path / 'decoder.pt'
    torch.save(payload, checkpoint)
    restored, _ = load_graph_feature_decoder(checkpoint)
    restored.eval()
    batch = GraphBatch.from_graphs([graph], vocabulary, 4)
    torch.testing.assert_close(restored(batch), model(batch), atol=0, rtol=0)
    assert not restored.encoder.object_embedding.requires_grad
    for key, value, message in [('channels', 18, 'output dimension'), ('grid_size', 0, 'positive integer'),
                                ('kind', 'unknown', 'supported kind')]:
        bad = {**payload, 'target_contract': {**payload['target_contract'], key: value}}
        torch.save(bad, checkpoint)
        with pytest.raises(ValueError, match=message):
            load_graph_feature_decoder(checkpoint)
    for key, value, message in [('format', 'graph_feature_decoder_v1', 'migrate historical'),
                                ('vocabulary_checksum', 'wrong', 'vocabulary checksum'),
                                ('feature_identity', {}, 'resolved frozen feature revision')]:
        torch.save({**payload, key: value}, checkpoint)
        with pytest.raises(ValueError, match=message):
            load_graph_feature_decoder(checkpoint)

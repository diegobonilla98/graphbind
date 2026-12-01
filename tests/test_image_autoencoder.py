from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import json
import pytest
import torch
from graphbind.autoencoder import ImageGraphAutoencoder, autoencoder_objective, parser_kl
from graphbind.autoencoder_training import AutoencoderTrainConfig, initialize_curriculum_stage, load_autoencoder, train_autoencoder
from graphbind.backbones import TinyBackbone
from graphbind.data import read_examples
from graphbind.discrete import GraphBatch
from graphbind.features import FeatureDataset, cache_image_features, collate_features, write_feature_manifest
from graphbind.image_data import ImageGraphExample
from graphbind.inference import ImageGraphAutoencoderAPI
from graphbind.parser import GraphPrediction
from graphbind.schema import SceneGraph, Vocabulary
from graphbind.toy import make_toy_dataset
from graphbind.pretraining_pilot import checkpoint_pilot, make_pilot_model, objective_step
from graphbind.checkpoint import restore_rng


@pytest.fixture
def feature_corpus(tmp_path, tiny_config):
    torch.manual_seed(31)
    tiny_config.backbone_tuning = "frozen"
    tiny_config.graph_layers = 1
    tiny_config.max_nodes = 3
    make_toy_dataset(tmp_path / "images", max_families=24, renderings=1)
    backbone = TinyBackbone(tiny_config)
    for split in ["train", "val"]:
        source = read_examples(tmp_path / "images" / f"{split}.jsonl")
        unique = {}
        for row in source:
            unique.setdefault(row.image_path, row)
        examples = [ImageGraphExample(id=r.id, image_path=r.image_path, source_group=r.source_group,
                    split=split, graph=r.image_graph) for r in list(unique.values())[:4]]
        records = cache_image_features(backbone, examples, tmp_path / "cache", store_tokens=True, batch_size=2, amp=False)
        write_feature_manifest(tmp_path / f"{split}.jsonl", records)
    return tmp_path


def test_autoencoder_export_is_the_entire_reconstruction(vocabulary, graph, tiny_config):
    torch.manual_seed(41)
    model = ImageGraphAutoencoder(tiny_config, vocabulary, 17).eval()
    tokens = torch.randn(2, 5, 17, requires_grad=True)
    result = model(tokens, torch.zeros(2, 5, dtype=torch.bool))
    exported = result.graph.to_graphs(vocabulary)
    restored = GraphBatch.from_graphs(exported, vocabulary, tiny_config.max_nodes)
    torch.testing.assert_close(result.features, model.decode_graph(restored), atol=2e-6, rtol=0)
    torch.testing.assert_close(result.features, model.decode_graph(result.graph.permute(torch.arange(3, -1, -1))), atol=2e-6, rtol=0)
    result.features.square().sum().backward()
    assert tokens.grad is None
    explicit = GraphBatch.from_graphs([graph], vocabulary, tiny_config.max_nodes)
    edited = graph.model_copy(deep=True)
    for edge in edited.edges:
        edge.source, edge.target = edge.target, edge.source
    reverse = GraphBatch.from_graphs([edited], vocabulary, tiny_config.max_nodes)
    assert not torch.allclose(model.decode_graph(explicit), model.decode_graph(reverse), atol=1e-5)


@pytest.mark.parametrize("estimator", ["reinforce", "straight_through"])
def test_reconstruction_gradients_and_fixed_reference(vocabulary, tiny_config, graph, estimator):
    torch.manual_seed(7)
    model = ImageGraphAutoencoder(tiny_config, vocabulary, 16).train()
    model.parser.object_head.bias.data[0] = -10
    model.anchor_parser()
    batch = {"target": torch.randn(3, 16, requires_grad=True), "tokens": torch.randn(3, 2, 16),
             "padding": torch.zeros(3, 2, dtype=torch.bool),
             "examples": [ImageGraphExample(id=str(i), image_path="unused", source_group=str(i), split="train", graph=graph) for i in range(3)]}
    loss, metrics = autoencoder_objective(model, batch, "joint", torch.tensor(1.), estimator=estimator, graph_weight=0.)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.parser.object_head.weight.grad.abs().sum() > 0
    assert model.parser.relation_head[-1].weight.grad.abs().sum() > 0
    assert model.reconstructor.weight.grad.abs().sum() > 0
    assert batch["target"].grad is None
    assert all(p.grad is None for p in model.reference_parser.parameters())
    assert abs(metrics["reference_kl"]) < 1e-6


def test_reference_kl_marginalizes_inactive_attributes_and_self_edges():
    objects = torch.zeros(1, 1, 2)
    attributes = torch.tensor([[[torch.log(torch.tensor(3.)).item()]]])
    edges = torch.full((1, 1, 1, 1), 100.)
    boxes = torch.zeros(1, 1, 4)
    prediction = GraphPrediction(objects, attributes, edges, boxes)
    reference = GraphPrediction(objects, torch.zeros_like(attributes), -edges, boxes)
    expected = 0.5 * (0.75 * torch.log(torch.tensor(1.5)) + 0.25 * torch.log(torch.tensor(0.5)))
    torch.testing.assert_close(parser_kl(prediction, reference), expected)


def test_joint_objective_depends_on_feature_target_not_annotation(vocabulary, tiny_config, graph):
    torch.manual_seed(63)
    model = ImageGraphAutoencoder(tiny_config, vocabulary, 16)
    batch = {"target": torch.randn(2, 16), "tokens": torch.randn(2, 1, 16),
             "padding": torch.zeros(2, 1, dtype=torch.bool),
             "examples": [ImageGraphExample(id=str(i), image_path="unused", source_group=str(i), split="train", graph=graph) for i in range(2)]}
    first, metrics = autoencoder_objective(model, batch, "joint", torch.tensor(1.), estimator="straight_through", graph_weight=0)
    for row in batch["examples"]:
        row.graph = SceneGraph(nodes=[])
    unlabeled, _ = autoencoder_objective(model, batch, "joint", torch.tensor(1.), estimator="straight_through", graph_weight=0)
    torch.testing.assert_close(first, unlabeled, atol=0, rtol=0)
    batch["target"] = batch["target"] + 10
    changed, _ = autoencoder_objective(model, batch, "joint", torch.tensor(1.), estimator="straight_through", graph_weight=0)
    assert changed > first
    assert metrics["graph_supervision"] == 0


def test_feature_cache_provenance_and_input_ablation(feature_corpus):
    pooled = FeatureDataset(feature_corpus / "train.jsonl")
    tokens = FeatureDataset(feature_corpus / "train.jsonl", input_kind="tokens")
    assert pooled[0]["tokens"].shape[0] == 1
    assert tokens[0]["tokens"].shape[0] == 64
    assert pooled[0]["target"].norm().item() == pytest.approx(1., abs=1e-6)
    path = Path(pooled.records[0]["feature_path"])
    payload = torch.load(path, weights_only=True)
    payload["cache_signature"] = "different-backbone"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="provenance"):
        pooled[0]


def test_staged_training_exact_resume_and_changed_data_rejected(feature_corpus, tiny_config):
    root = feature_corpus
    config = AutoencoderTrainConfig(train_path=str(root / "train.jsonl"), val_path=str(root / "val.jsonl"),
        vocabulary_path=str(root / "images/vocabulary.json"), output_dir=str(root / "resumed"),
        model=tiny_config, batch_size=2, decoder_epochs=1, parser_epochs=1, joint_epochs=1,
        max_epochs_this_run=2, policy_samples=2, amp=False, device="cpu")
    train_autoencoder(config)
    config.resume_path = str(root / "resumed/last.pt")
    config.max_epochs_this_run = None
    resumed = train_autoencoder(config)
    loaded, payload = load_autoencoder(config.resume_path)
    assert payload["epoch"] == 3 and payload["step"] == 6
    full = deepcopy(config)
    full.resume_path = None
    full.output_dir = str(root / "full")
    uninterrupted = train_autoencoder(full)
    for name, value in resumed.state_dict().items():
        torch.testing.assert_close(value, uninterrupted.state_dict()[name], atol=0, rtol=0)
        torch.testing.assert_close(value, loaded.state_dict()[name], atol=0, rtol=0)
    rows = [json.loads(line) for line in (root / "resumed/metrics.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in rows] == ["decoder", "parser", "joint"]
    assert rows[-1]["validation"]["json_roundtrip_max_abs_error"] < 2e-6
    api = ImageGraphAutoencoderAPI(config.resume_path)
    batch = collate_features([FeatureDataset(root / "val.jsonl")[0]])
    encoded = api.encode_features(batch["target"])
    torch.testing.assert_close(encoded.features, api.encode_graphs(encoded.graph.to_graphs(api.model.vocabulary)), atol=2e-6, rtol=0)
    assert payload["feature_identity"]["revision"]
    config.kl_weight *= 2
    with pytest.raises(ValueError, match="differs"):
        train_autoencoder(config)


def test_joint_training_can_use_unlabeled_features(feature_corpus, tiny_config):
    root = feature_corpus
    records = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
    for record in records:
        record["example"]["graph"] = {"nodes": [], "edges": []}
    write_feature_manifest(root / "unlabeled.jsonl", records)
    config = AutoencoderTrainConfig(train_path=str(root / "train.jsonl"), val_path=str(root / "val.jsonl"),
        joint_train_path=str(root / "unlabeled.jsonl"), vocabulary_path=str(root / "images/vocabulary.json"),
        output_dir=str(root / "unlabeled_run"), model=tiny_config, batch_size=4,
        decoder_epochs=1, parser_epochs=1, joint_epochs=1, policy_samples=2, amp=False, device="cpu")
    model = train_autoencoder(config)
    rows = [json.loads(line) for line in (root / "unlabeled_run/metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["train"]["graph_supervision"] == 0
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())


def test_parser_pretraining_and_guarded_curriculum_initialization(feature_corpus, tiny_config):
    root = feature_corpus
    config = AutoencoderTrainConfig(train_path=str(root / 'train.jsonl'), val_path=str(root / 'val.jsonl'),
        vocabulary_path=str(root / 'images/vocabulary.json'), output_dir=str(root / 'parser_pretraining'),
        model=tiny_config, batch_size=4, decoder_epochs=0, parser_epochs=1, joint_epochs=0, amp=False, device='cpu')
    trained = train_autoencoder(config)
    metrics = json.loads((root / 'parser_pretraining/metrics.jsonl').read_text())
    assert metrics['phase'] == 'parser' and metrics['selection_metric'] == 'negative_graph_supervision'
    assert metrics['train']['reconstruction'] == 0
    checkpoint = root / 'parser_pretraining/last.pt'
    feature_identity = FeatureDataset(root / 'train.jsonl').identity
    fresh = ImageGraphAutoencoder(tiny_config, trained.vocabulary, trained.feature_dim)
    initialize_curriculum_stage(fresh, checkpoint, feature_identity)
    for name, value in trained.state_dict().items():
        torch.testing.assert_close(value, fresh.state_dict()[name], atol=0, rtol=0)
    with pytest.raises(ValueError, match='feature identity'):
        initialize_curriculum_stage(fresh, checkpoint, {})
    different = deepcopy(tiny_config)
    different.max_nodes += 1
    with pytest.raises(ValueError, match='architecture'):
        initialize_curriculum_stage(ImageGraphAutoencoder(different, trained.vocabulary, trained.feature_dim), checkpoint, feature_identity)
    with pytest.raises(ValueError, match='resume'):
        AutoencoderTrainConfig(resume_path=str(checkpoint), initialize_from_checkpoint=str(checkpoint))


@pytest.mark.parametrize('input_kind', ['pooled', 'tokens'])
def test_streamed_partial_optimizer_checkpoint_resume(feature_corpus, tiny_config, input_kind):
    data = FeatureDataset(feature_corpus / 'train.jsonl', input_kind)
    vocabulary = Vocabulary.load(feature_corpus / 'images/vocabulary.json')
    settings = {'seed': 5, 'model': asdict(tiny_config), 'device': 'cpu', 'amp': False, 'prior': {},
        'learning_rate': .0002, 'weight_decay': .01, 'epochs': 2, 'chunk_rows': 2,
        'output_dir': str(feature_corpus), 'data_dir': str(feature_corpus), 'input_kind': input_kind}
    model, prior = make_pilot_model(settings, data, vocabulary)
    optimizer = torch.optim.AdamW(model.parser.parameters(), lr=.0002, weight_decay=.01)
    row = data[0]
    row['example'].graph.nodes_complete = False
    row['example'].graph.edges_complete = False
    for node in row['example'].graph.nodes:
        node.attributes_complete = False
    objective_step(model, prior, row, settings, optimizer)
    checkpoint = feature_corpus / 'partial.pt'
    checkpoint_pilot(checkpoint, model, optimizer, settings, 1, 1, 3., data, 'test')
    objective_step(model, prior, row, settings, optimizer)
    expected = deepcopy(model.state_dict())
    restored, payload = load_autoencoder(checkpoint)
    restored_optimizer = torch.optim.AdamW(restored.parser.parameters(), lr=.0002, weight_decay=.01)
    restored_optimizer.load_state_dict(payload['optimizer'])
    restore_rng(payload)
    objective_step(restored, prior, row, settings, restored_optimizer)
    for name, value in expected.items():
        torch.testing.assert_close(value, restored.state_dict()[name], atol=0, rtol=0)

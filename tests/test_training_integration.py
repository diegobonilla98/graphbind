from pathlib import Path
import torch
from graphbind.backbones import LoRALinear
from graphbind.checkpoint import read_checkpoint
from graphbind.config import ModelConfig, TrainConfig
from graphbind.data import read_examples, write_examples
from graphbind.toy import make_toy_dataset
from graphbind.training import train


def test_lora_zero_initialization_and_gradients():
    torch.manual_seed(11)
    linear = torch.nn.Linear(8, 8)
    value = torch.randn(3, 8)
    expected = linear(value).detach()
    wrapped = LoRALinear(linear, 2, 4)
    assert torch.allclose(wrapped(value), expected)
    wrapped(value).square().mean().backward()
    assert wrapped.base.weight.grad is None
    assert wrapped.lora_b.grad.abs().sum() > 0


def test_production_training_checkpoint_and_resume(tmp_path):
    data = tmp_path / "data"
    make_toy_dataset(data, max_families=24, renderings=1)
    train_rows, val_rows = read_examples(data / "train.jsonl"), read_examples(data / "val.jsonl")
    write_examples(train_rows[:8], data / "train_small.jsonl")
    write_examples(val_rows[:8], data / "val_small.jsonl")
    config = TrainConfig(train_path=str(data / "train_small.jsonl"), val_path=str(data / "val_small.jsonl"), vocabulary_path=str(data / "vocabulary.json"), output_dir=str(tmp_path / "run"), batch_size=4, epochs=1, graph_warmup_epochs=1, log_every=1000, amp=False,
        model=ModelConfig(backbone="tiny", backbone_tuning="full", dim=16, heads=2, max_nodes=3, parser_layers=1, graph_layers=1, output_dim=16, semantic_initialization=False))
    model = train(config)
    checkpoint = Path(config.output_dir) / "last.pt"
    loaded, metadata = read_checkpoint(checkpoint)
    assert metadata["epoch"] == 1
    assert metadata["step"] == 2
    config.resume_path = str(checkpoint)
    config.epochs = 2
    train(config)
    resumed, metadata = read_checkpoint(checkpoint)
    assert metadata["epoch"] == 2 and metadata["step"] == 4
    assert all(torch.isfinite(value).all() for value in resumed.state_dict().values())


def test_ablation_paths_are_explicit(vocabulary, tiny_config):
    from graphbind.model import GraphBind
    for mode in ["strict", "auxiliary", "plain"]:
        tiny_config.mode = mode
        model = GraphBind(tiny_config, vocabulary).eval()
        with torch.no_grad():
            output = model.encode_text(model.backbone.prepare_text(["dog chases cat"]))
        assert torch.isfinite(output.embedding).all()
        assert (output.graph is None) == (mode == "plain")
        assert hasattr(model, "text_projection") == (mode != "strict")

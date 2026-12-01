import torch
from graphbind.checkpoint import read_checkpoint, write_checkpoint
from graphbind.config import TrainConfig
from graphbind.discrete import GraphBatch
from graphbind.model import GraphBind


def test_checkpoint_reproduces_embedding(tmp_path, vocabulary, graph, tiny_config):
    torch.manual_seed(9)
    model = GraphBind(tiny_config, vocabulary).eval()
    batch = GraphBatch.from_graphs([graph], vocabulary, tiny_config.max_nodes)
    expected = model.graph_encoder(batch).detach()
    path = tmp_path / "model.pt"
    write_checkpoint(path, model, TrainConfig(model=tiny_config))
    loaded, metadata = read_checkpoint(path)
    loaded.eval()
    assert torch.allclose(expected, loaded.graph_encoder(batch), atol=1e-7)
    assert metadata["vocabulary_hash"] == vocabulary.fingerprint()

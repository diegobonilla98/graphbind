import pytest
import torch


def test_huggingface_siglip_adapter_contract(tiny_config):
    transformers = pytest.importorskip("transformers", reason="Optional pretrained dependency is not installed")
    from graphbind.backbones import SigLIP2Backbone
    configuration = transformers.SiglipConfig(
        text_config={"vocab_size": 32, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 16, "projection_size": 32},
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "image_size": 32, "patch_size": 8},
    )
    backbone = SigLIP2Backbone.__new__(SigLIP2Backbone)
    torch.nn.Module.__init__(backbone)
    backbone.config = tiny_config
    backbone.net = transformers.SiglipModel(configuration)
    image = backbone.image({"pixel_values": torch.randn(2, 3, 32, 32)})
    text = backbone.text({"input_ids": torch.randint(0, 32, (2, 16)), "attention_mask": torch.ones(2, 16, dtype=torch.long)})
    assert image.tokens.shape == (2, 16, 32)
    assert text.tokens.shape == (2, 16, 32)

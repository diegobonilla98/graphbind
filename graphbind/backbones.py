from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import re
import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .config import ModelConfig


@dataclass
class TokenBatch:
    tokens: Tensor
    padding: Tensor
    pooled: Tensor


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.base = base.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=5 ** 0.5)
        self.scale = alpha / rank

    def forward(self, value: Tensor) -> Tensor:
        return self.base(value) + F.linear(F.linear(value, self.lora_a), self.lora_b) * self.scale


def attach_lora(module: nn.Module, rank: int, alpha: float) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in {"q_proj", "k_proj", "v_proj", "out_proj"}:
            setattr(module, name, LoRALinear(child, rank, alpha))
            count += 1
        else:
            count += attach_lora(child, rank, alpha)
    return count


class TinyBackbone(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.image_dim = self.text_dim = config.dim
        patches = (config.tiny_image_size // config.tiny_patch_size) ** 2
        self.image_patch = nn.Conv2d(3, config.dim, config.tiny_patch_size, config.tiny_patch_size)
        self.image_positions = nn.Parameter(torch.randn(1, patches, config.dim) * 0.02)
        self.text_embedding = nn.Embedding(config.tiny_vocab_size, config.dim, padding_idx=0)
        self.text_positions = nn.Parameter(torch.randn(1, config.tiny_text_length, config.dim) * 0.02)
        layer = nn.TransformerEncoderLayer(config.dim, config.heads, 4 * config.dim, config.dropout, batch_first=True, norm_first=True)
        self.image_encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        layer = nn.TransformerEncoderLayer(config.dim, config.heads, 4 * config.dim, config.dropout, batch_first=True, norm_first=True)
        self.text_encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.image_norm = nn.LayerNorm(config.dim)
        self.text_norm = nn.LayerNorm(config.dim)

    def prepare_images(self, images: list[Image.Image]) -> dict[str, Tensor]:
        size = self.config.tiny_image_size
        values = np.stack([np.asarray(im.convert("RGB").resize((size, size)), dtype=np.float32).copy() / 255 for im in images])
        return {"pixel_values": torch.from_numpy(values).permute(0, 3, 1, 2)}

    def prepare_text(self, captions: list[str]) -> dict[str, Tensor]:
        length, vocabulary = self.config.tiny_text_length, self.config.tiny_vocab_size
        tokens = torch.zeros(len(captions), length, dtype=torch.long)
        mask = torch.zeros_like(tokens)
        for i, caption in enumerate(captions):
            words = ["<begin>"] + re.findall(r"\w+|[^\w\s]", caption.lower()) + ["<end>"]
            if len(words) > length:
                raise ValueError("Tiny tokenizer length exceeded")
            ids = [1 + int.from_bytes(hashlib.sha256(w.encode()).digest()[:8], "little") % (vocabulary - 1) for w in words]
            tokens[i, :len(ids)] = torch.tensor(ids)
            mask[i, :len(ids)] = 1
        return {"input_ids": tokens, "attention_mask": mask}

    def image(self, values: dict[str, Tensor]) -> TokenBatch:
        x = self.image_patch(values["pixel_values"]).flatten(2).transpose(1, 2)
        x = self.image_norm(self.image_encoder(x + self.image_positions))
        return TokenBatch(x, torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device), x.mean(1))

    def text(self, values: dict[str, Tensor]) -> TokenBatch:
        padding = ~values["attention_mask"].bool()
        x = self.text_embedding(values["input_ids"]) + self.text_positions
        x = self.text_norm(self.text_encoder(x, src_key_padding_mask=padding))
        mask = (~padding).to(x.dtype)
        pooled = (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return TokenBatch(x, padding, pooled)


class SigLIP2Backbone(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        from transformers import AutoModel, AutoProcessor
        self.config = config
        self.net = AutoModel.from_pretrained(config.backbone_id, revision=config.backbone_revision)
        self.processor = AutoProcessor.from_pretrained(config.backbone_id, revision=config.backbone_revision)
        self.resolved_revision = getattr(self.net.config, "_commit_hash", None)
        self.image_dim = self.net.config.vision_config.hidden_size
        self.text_dim = self.net.config.text_config.hidden_size
        if "naflex" in config.backbone_id.lower():
            raise ValueError("This adapter supports fixed-resolution SigLIP2, not NaFlex")
        if config.backbone_tuning in {"frozen", "lora"}:
            self.net.requires_grad_(False)
        if config.backbone_tuning == "lora":
            count = attach_lora(self.net, config.lora_rank, config.lora_alpha)
            if count == 0:
                raise RuntimeError("No attention projections matched the LoRA adapter")

    def train(self, mode=True):
        super().train(mode)
        if self.config.backbone_tuning == "frozen":
            self.net.eval()
        return self

    def prepare_images(self, images: list[Image.Image]) -> dict[str, Tensor]:
        return dict(self.processor(images=images, return_tensors="pt"))

    def prepare_text(self, captions: list[str]) -> dict[str, Tensor]:
        length = self.net.config.text_config.max_position_embeddings
        lengths = self.processor.tokenizer(captions, truncation=False)["input_ids"]
        if any(len(x) > length for x in lengths):
            raise ValueError(f"Caption exceeds the {length}-token SigLIP2 limit; split it rather than silently truncate")
        return dict(self.processor.tokenizer(captions, padding="max_length", max_length=length, truncation=False, return_tensors="pt"))

    def image(self, values: dict[str, Tensor]) -> TokenBatch:
        context = torch.no_grad() if self.config.backbone_tuning == "frozen" else nullcontext()
        with context:
            output = self.net.vision_model(**values, return_dict=True)
        tokens = output.last_hidden_state
        return TokenBatch(tokens, torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device), output.pooler_output)

    def text(self, values: dict[str, Tensor]) -> TokenBatch:
        context = torch.no_grad() if self.config.backbone_tuning == "frozen" else nullcontext()
        with context:
            output = self.net.text_model(input_ids=values["input_ids"], attention_mask=values.get("attention_mask"), return_dict=True)
        mask = values.get("attention_mask", torch.ones_like(values["input_ids"]))
        return TokenBatch(output.last_hidden_state, ~mask.bool(), output.pooler_output)

    @torch.no_grad()
    def label_vectors(self, labels: list[str], device: torch.device) -> Tensor:
        was_training = self.training
        self.eval()
        values = []
        for start in range(0, len(labels), 64):
            data = {k: v.to(device) for k, v in self.prepare_text(labels[start:start + 64]).items()}
            values.append(self.text(data).pooled.float())
        self.train(was_training)
        return F.normalize(torch.cat(values), dim=-1)


def make_backbone(config: ModelConfig) -> nn.Module:
    if config.backbone == "tiny":
        return TinyBackbone(config)
    if config.backbone == "siglip2":
        return SigLIP2Backbone(config)
    raise ValueError(f"Unsupported backbone: {config.backbone}")

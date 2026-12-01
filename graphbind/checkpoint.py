from dataclasses import asdict
from pathlib import Path
import json
import os
import random
import torch
from .config import ModelConfig, TrainConfig
from .model import GraphBind
from .schema import Vocabulary


def write_checkpoint(path, model, config, optimizer=None, scaler=None, epoch=0, step=0, best_score=-1.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frozen_names = {name for name, param in model.named_parameters() if not param.requires_grad}
    omitted = sorted(name for name in model.state_dict() if name.startswith("backbone.net.") and name in frozen_names)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if k not in omitted}
    model_config = asdict(model.config)
    if model.config.backbone == "siglip2":
        revision = getattr(model.backbone, "resolved_revision", None)
        if revision:
            model_config["backbone_revision"] = revision
    payload = {
        "format_version": 1,
        "model": state,
        "omitted_frozen_keys": omitted,
        "model_config": model_config,
        "vocabulary": model.vocabulary.as_dict(),
        "vocabulary_hash": model.vocabulary.fingerprint(),
        "training_config": asdict(config),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "step": step,
        "best_score": best_score,
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def read_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format")
    vocabulary_data = payload["vocabulary"]
    vocabulary = Vocabulary(**{k: tuple(tuple(x) if isinstance(x, list) else x for x in v) for k, v in vocabulary_data.items()})
    if vocabulary.fingerprint() != payload["vocabulary_hash"]:
        raise ValueError("Vocabulary checksum mismatch")
    model = GraphBind(ModelConfig(**payload["model_config"]), vocabulary).to(device)
    result = model.load_state_dict(payload["model"], strict=False)
    if sorted(result.missing_keys) != sorted(payload["omitted_frozen_keys"]) or result.unexpected_keys:
        raise ValueError(f"Checkpoint is incompatible: {result}")
    return model, payload


def restore_rng(payload):
    torch.set_rng_state(payload["torch_rng"])
    random.setstate(payload["python_rng"])
    if torch.cuda.is_available() and payload["cuda_rng"]:
        torch.cuda.set_rng_state_all(payload["cuda_rng"])

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import torch
from PIL import Image
from torch.utils.data import Dataset
from .backbones import TinyBackbone
from .image_data import ImageGraphExample, atomic_json, image_sha256


def backbone_identity(backbone) -> dict:
    configuration = asdict(backbone.config)
    if isinstance(backbone, TinyBackbone):
        digest = hashlib.sha256()
        for name, tensor in backbone.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        revision = digest.hexdigest()
        processor = {k: v for k, v in configuration.items() if k.startswith("tiny_")}
    else:
        revision = backbone.resolved_revision
        if not revision:
            raise ValueError("Feature extraction requires a resolved pretrained revision")
        processor = backbone.processor.image_processor.to_dict()
    return {"backbone": configuration["backbone"], "model_id": configuration["backbone_id"],
            "revision": revision, "image_processor": processor, "torch": str(torch.__version__)}


@torch.inference_mode()
def cache_image_features(backbone, rows: list[ImageGraphExample], root: str | Path,
                         store_tokens: bool = False, batch_size: int = 8, amp: bool = True) -> list[dict]:
    if batch_size < 1:
        raise ValueError("Feature batch size must be positive")
    if backbone.config.backbone_tuning != "frozen":
        raise ValueError("Feature targets must come from a frozen backbone")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    backbone.eval().requires_grad_(False)
    device = next(backbone.parameters()).device
    identity = {**backbone_identity(backbone), "store_tokens": store_tokens,
                "precision": "bfloat16" if amp and device.type == "cuda" else "float32"}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    metadata_path = root / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text())["signature"] != signature:
        raise ValueError("Feature cache identity differs; choose a new cache directory")
    atomic_json(metadata_path, {"signature": signature, "identity": identity})
    records, pending = [], {}
    for row in rows:
        digest = image_sha256(row.image_path)
        key = hashlib.sha256(f"{signature}:{digest}".encode()).hexdigest()
        destination = root / f"{key}.pt"
        records.append({"example": row.model_dump(), "feature_path": str(destination),
                        "image_sha256": digest, "cache_signature": signature})
        if not destination.exists():
            pending[key] = (row.image_path, destination, digest)
    values = list(pending.values())
    for start in range(0, len(values), batch_size):
        selected = values[start:start + batch_size]
        images = []
        for path, _, _ in selected:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())
        inputs = {k: v.to(device) for k, v in backbone.prepare_images(images).items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            output = backbone.image(inputs)
        if not torch.isfinite(output.pooled).all() or not torch.isfinite(output.tokens).all():
            raise FloatingPointError("Nonfinite frozen image features")
        for i, (_, destination, digest) in enumerate(selected):
            payload = {"pooled": output.pooled[i].float().cpu().clone(), "cache_signature": signature,
                       "image_sha256": digest}
            if store_tokens:
                payload.update(tokens=output.tokens[i].cpu().clone(), padding=output.padding[i].cpu().clone())
            temporary = destination.with_suffix(".tmp")
            torch.save(payload, temporary)
            temporary.replace(destination)
    return records


def write_feature_manifest(path: str | Path, records: list[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    temporary.replace(path)


class FeatureDataset(Dataset):
    def __init__(self, path: str | Path, input_kind: str = "pooled", normalize: bool = True):
        path = Path(path).resolve()
        self.records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not self.records or input_kind not in {"pooled", "tokens"}:
            raise ValueError("A nonempty feature manifest and pooled/tokens input kind are required")
        self.examples = [ImageGraphExample.model_validate(row["example"]) for row in self.records]
        if len({e.id for e in self.examples}) != len(self.examples):
            raise ValueError("Duplicate IDs in feature manifest")
        signatures = {r["cache_signature"] for r in self.records}
        if len(signatures) != 1:
            raise ValueError("Feature manifest mixes incompatible backbone caches")
        self.signature = signatures.pop()
        self.input_kind, self.normalize = input_kind, normalize
        for record in self.records:
            feature_path = Path(record["feature_path"])
            record["feature_path"] = str(feature_path if feature_path.is_absolute() else path.parent / feature_path)
        metadata = json.loads((Path(self.records[0]["feature_path"]).parent / "metadata.json").read_text())
        self.identity = metadata["identity"]
        calculated = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()
        if metadata["signature"] != self.signature or calculated != self.signature:
            raise ValueError("Feature cache metadata checksum mismatch")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        values = torch.load(record["feature_path"], map_location="cpu", weights_only=True)
        if values["cache_signature"] != self.signature or values["image_sha256"] != record["image_sha256"]:
            raise ValueError("Feature provenance mismatch")
        pooled = values["pooled"].float()
        if pooled.ndim != 1 or not torch.isfinite(pooled).all():
            raise ValueError("Cached pooled feature must be a finite vector")
        target = torch.nn.functional.normalize(pooled, dim=0) if self.normalize else pooled
        if self.input_kind == "tokens":
            if "tokens" not in values:
                raise ValueError("Patch-token input requires a cache created with store_tokens=True")
            tokens, padding = values["tokens"].float(), values["padding"].bool()
        else:
            tokens, padding = target.unsqueeze(0), torch.zeros(1, dtype=torch.bool)
        if tokens.ndim != 2 or tokens.shape[-1] != len(target) or padding.shape != tokens.shape[:1]:
            raise ValueError("Cached feature token shapes are incompatible with the pooled target")
        if not torch.isfinite(tokens).all() or padding.all():
            raise ValueError("Cached tokens must be finite and include at least one unmasked token")
        return {"target": target, "tokens": tokens, "padding": padding, "example": self.examples[index]}


def collate_features(rows: list[dict]) -> dict:
    return {"target": torch.stack([r["target"] for r in rows]),
            "tokens": torch.stack([r["tokens"] for r in rows]),
            "padding": torch.stack([r["padding"] for r in rows]),
            "examples": [r["example"] for r in rows]}

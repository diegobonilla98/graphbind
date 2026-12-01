from pathlib import Path
import torch
from PIL import Image
from .checkpoint import read_checkpoint
from .discrete import GraphBatch
from .schema import SceneGraph
from .autoencoder_training import load_autoencoder
from .backbones import make_backbone
from .config import ModelConfig


class GraphBindRetriever:
    def __init__(self, checkpoint, device="cpu"):
        self.model, self.metadata = read_checkpoint(checkpoint, device)
        self.model.eval()

    @torch.inference_mode()
    def encode_images(self, paths: list[str | Path], batch_size=8):
        embeddings, graphs = [], []
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB").copy())
            values = self.model.inputs_to_device(self.model.backbone.prepare_images(images))
            result = self.model.encode_image(values)
            embeddings.append(result.embedding.cpu())
            if result.graph is not None:
                graphs.extend(result.graph.to_graphs(self.model.vocabulary))
        if not embeddings:
            raise ValueError("At least one image is required")
        return torch.cat(embeddings), graphs

    @torch.inference_mode()
    def encode_texts(self, captions: list[str], batch_size=8):
        embeddings, graphs = [], []
        for start in range(0, len(captions), batch_size):
            values = self.model.inputs_to_device(self.model.backbone.prepare_text(captions[start:start + batch_size]))
            result = self.model.encode_text(values)
            embeddings.append(result.embedding.cpu())
            if result.graph is not None:
                graphs.extend(result.graph.to_graphs(self.model.vocabulary))
        if not embeddings:
            raise ValueError("At least one caption is required")
        return torch.cat(embeddings), graphs

    @torch.inference_mode()
    def encode_graphs(self, graphs: list[SceneGraph]):
        if self.model.config.mode != "strict":
            raise ValueError("Intervention scores are only comparable in strict mode")
        values = GraphBatch.from_graphs(graphs, self.model.vocabulary, self.model.config.max_nodes, self.model.device)
        return self.model.graph_encoder(values).cpu()


class ImageGraphAutoencoderAPI:
    def __init__(self, checkpoint: str | Path, device="cpu"):
        self.model, self.metadata = load_autoencoder(checkpoint, device)
        self.model.eval()
        self.backbone = None

    @torch.inference_mode()
    def encode_features(self, pooled: torch.Tensor, tokens: torch.Tensor | None = None,
                        padding: torch.Tensor | None = None):
        pooled = pooled.to(self.model.device).float()
        if pooled.ndim != 2 or pooled.shape[-1] != self.model.feature_dim or not torch.isfinite(pooled).all():
            raise ValueError("Expected finite [batch, feature_dim] pooled features from the checkpoint's frozen backbone")
        if self.metadata["config"]["normalize_targets"]:
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
        if self.metadata["config"]["input_kind"] == "pooled":
            tokens = pooled[:, None]
            padding = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=self.model.device)
        elif tokens is None or padding is None:
            raise ValueError("This checkpoint requires patch tokens and their padding mask")
        return self.model(tokens.to(self.model.device), padding.to(self.model.device))

    @torch.inference_mode()
    def encode_graphs(self, graphs: list[SceneGraph]):
        values = GraphBatch.from_graphs(graphs, self.model.vocabulary, self.model.config.max_nodes, self.model.device)
        return self.model.decode_graph(values).cpu()

    @torch.inference_mode()
    def encode_images(self, paths: list[str | Path]):
        if not paths:
            raise ValueError("At least one image is required")
        identity = self.metadata["feature_identity"]
        if identity["backbone"] == "tiny":
            raise ValueError("Tiny checkpoints require their original cached features; pretrained image inference uses the recorded Hugging Face revision")
        if self.backbone is None:
            config = ModelConfig(backbone=identity["backbone"], backbone_id=identity["model_id"],
                                 backbone_revision=identity["revision"], backbone_tuning="frozen")
            self.backbone = make_backbone(config).to(self.model.device).eval()
            if self.backbone.processor.image_processor.to_dict() != identity["image_processor"]:
                raise ValueError("Image preprocessing differs from the frozen feature cache")
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())
        values = {k: v.to(self.model.device) for k, v in self.backbone.prepare_images(images).items()}
        amp = identity["precision"] == "bfloat16" and self.model.device.type == "cuda"
        with torch.autocast(self.model.device.type, dtype=torch.bfloat16, enabled=amp):
            features = self.backbone.image(values)
        return self.encode_features(features.pooled, features.tokens.float(), features.padding)

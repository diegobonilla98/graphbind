from pathlib import Path
import hashlib
import numpy as np
import torch
from PIL import Image
from mmengine.config import Config
from mmengine.dataset import Compose
from mmdet.apis import init_detector
from .discovery import DiscoveredRegion, RegionOrigin, UNIDENTIFIED_LABEL, pixel_valid_box


class PFRPNDiscovery:
    name = "pf-rpn"

    def __init__(self, config_path: str | Path, checkpoint: str | Path, device="cuda:0", confidence=0.05, max_detections=900, half=True):
        config_path, checkpoint = Path(config_path).resolve(), Path(checkpoint).resolve()
        config = Config.fromfile(str(config_path))
        config.model.backbone.with_cp = False
        config.model.encoder.num_cp = 0
        config.model.test_cfg.max_per_img = max_detections
        config.load_from = None
        self.model = init_detector(config, str(checkpoint), device=device).eval()
        self.model.dataset_meta = {"classes": ("object",)}
        if half:
            self.model.half()
        self.pipeline = Compose([
            dict(type="mmdet.LoadImageFromNDArray"),
            dict(type="mmdet.FixScaleResize", scale=(800, 1333), keep_ratio=True),
            dict(type="mmdet.PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"))])
        self.device, self.half, self.confidence = torch.device(device), half, confidence
        self.stream = torch.cuda.Stream(device=device) if self.device.type == "cuda" else None
        self.provenance = {"name": self.name, "checkpoint": str(checkpoint),
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "config_path": str(config_path), "config_text_sha256": hashlib.sha256(config.pretty_text.encode()).hexdigest(),
            "confidence": confidence, "max_detections": max_detections, "class_agnostic": True,
            "precision": "float16_weights_autocast" if half else "float32",
            "degenerate_geometry_policy":"Expand collapsed finite boxes to a boundary pixel; raw normalized boxes retained in origins"}

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> list[DiscoveredRegion]:
        array = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        data = self.pipeline({"img": array, "img_id": 0})
        batch = {"inputs": [data["inputs"]], "data_samples": [data["data_samples"]]}
        with torch.cuda.stream(self.stream), torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half and self.device.type == "cuda"):
            batch = self.model.data_preprocessor(batch, training=False)
            result = self.model(**batch, mode="predict")[0].pred_instances
            keep = result.scores >= self.confidence
            boxes, scores = result.bboxes[keep].float().cpu(), result.scores[keep].float().cpu().tolist()
        scale = torch.tensor([image.width, image.height, image.width, image.height])
        coordinates = (boxes / scale).tolist()
        regions = []
        for i, (box, score) in enumerate(zip(coordinates, scores)):
            origin = RegionOrigin(model=self.name, label=UNIDENTIFIED_LABEL, score=score, box=tuple(box))
            regions.append(DiscoveredRegion(id=f"pf{i:04d}", label=UNIDENTIFIED_LABEL,
                box=pixel_valid_box(tuple(box),image.width,image.height), origins=[origin]))
        return regions

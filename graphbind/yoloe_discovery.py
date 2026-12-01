from pathlib import Path
import hashlib
import torch
from PIL import Image
from ultralytics import YOLOE, __version__
from .discovery import DiscoveredRegion, RegionOrigin, pixel_valid_box


class YOLOEDiscovery:
    name = "yoloe-26m-pf"

    def __init__(self, checkpoint: str | Path, device="cuda:0", image_size=640, confidence=0.05, max_detections=300, half=True):
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.name.endswith("-seg-pf.pt"):
            raise ValueError("Discovery requires the prompt-free *-seg-pf.pt checkpoint")
        self.model = YOLOE(str(checkpoint))
        self.device, self.image_size = device, image_size
        self.confidence, self.max_detections, self.half = confidence, max_detections, half
        self.stream = torch.cuda.Stream(device=device) if str(device).startswith("cuda") else None
        self.provenance = {"name": self.name, "checkpoint": str(checkpoint),
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "ultralytics": __version__,
            "image_size": image_size, "confidence": confidence, "max_detections": max_detections,
            "precision": "float16" if half else "float32", "vocabulary_size": len(self.model.names)}

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> list[DiscoveredRegion]:
        with torch.cuda.stream(self.stream):
            result = self.model.predict(image, device=self.device, imgsz=self.image_size,
                conf=self.confidence, max_det=self.max_detections, half=self.half, verbose=False)[0]
            coordinates = result.boxes.xyxyn.float().cpu().tolist()
            scores = result.boxes.conf.float().cpu().tolist()
            classes = result.boxes.cls.int().cpu().tolist()
        regions = []
        for i, (box, score, class_) in enumerate(zip(coordinates, scores, classes)):
            label = result.names[class_]
            origin = RegionOrigin(model=self.name, label=label, score=score, box=tuple(box))
            regions.append(DiscoveredRegion(id=f"yolo{i:04d}", label=label,
                box=pixel_valid_box(tuple(box),image.width,image.height), origins=[origin]))
        return regions

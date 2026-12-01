from pathlib import Path
import hashlib
import torch
from torch import Tensor
from torchvision.ops import roi_align
from PIL import Image
from ultralytics import YOLOE
from .discovery import DiscoveredRegion, RegionOrigin, pixel_valid_box
from .image_data import image_sha256


def region_coordinates(boxes: Tensor, width: int, height: int, size: int) -> Tensor:
    if boxes.ndim != 2 or boxes.shape[-1] != 4 or min(width, height, size) < 1:
        raise ValueError('ROI coordinates require normalized xyxy boxes and positive image dimensions')
    if not torch.isfinite(boxes).all() or (boxes < 0).any() or (boxes > 1).any() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError('ROI coordinates must be finite positive normalized boxes')
    ratio = min(size / width, size / height)
    resized_width, resized_height = round(width * ratio), round(height * ratio)
    left = round((size - resized_width) / 2 - .1)
    top = round((size - resized_height) / 2 - .1)
    scale = boxes.new_tensor([width * ratio, height * ratio, width * ratio, height * ratio])
    offset = boxes.new_tensor([left, top, left, top])
    return boxes * scale + offset


class PretrainedRegionFeatures:
    def __init__(self, checkpoint: str | Path, image_size: int = 640, device: str = 'cuda'):
        self.model = YOLOE(str(checkpoint))
        self.head = self.model.model.model[-1]
        self.image_size, self.device = image_size, device
        if self.head.end2end:
            raise ValueError('This adapter requires the validated one-to-many prompt-free YOLOE head')
        self.features: list[Tensor | None] = [None] * 3
        self.hooks = [layer.register_forward_hook(self.capture(i)) for i, layer in enumerate(self.head.cv3)]
        self.identity = {'checkpoint_sha256': image_sha256(checkpoint), 'image_size': image_size,
            'feature_kind': 'native_cv3_multiscale_roi_v1', 'precision': 'float16',
            'names_sha256': hashlib.sha256(str(self.model.names).encode()).hexdigest()}
        self.names = [self.model.names[i] for i in range(len(self.model.names))]
        self.class_weights = torch.stack([layer.vocab.weight.detach().float().reshape(len(self.names), 256)
            for layer in self.head.lrpc])
        self.class_bias = torch.stack([layer.vocab.bias.detach().float() for layer in self.head.lrpc])

    def capture(self, index: int):
        def receive(module, inputs, output):
            self.features[index] = output.detach()
        return receive

    @torch.inference_mode()
    def image(self, image: Image.Image) -> list[DiscoveredRegion]:
        result = self.model.predict(image, device=self.device, imgsz=self.image_size, rect=False,
            conf=.05, max_det=300, half=True, verbose=False)[0]
        regions = []
        for i, (box, score, category) in enumerate(zip(result.boxes.xyxyn.float().cpu().tolist(),
                result.boxes.conf.float().cpu().tolist(), result.boxes.cls.int().cpu().tolist())):
            label = result.names[category]
            regions.append(DiscoveredRegion(id=f'yolo{i:04d}', label=label,
                box=pixel_valid_box(tuple(box), image.width, image.height),
                origins=[RegionOrigin(model='yoloe-26m-pf', label=label, score=score, box=tuple(box))]))
        return regions

    @torch.inference_mode()
    def pool(self, boxes: Tensor, width: int, height: int) -> Tensor:
        coordinates = region_coordinates(boxes.to(self.device).float(), width, height, self.image_size)
        if not len(boxes):
            return torch.empty(0, 768)
        values = []
        for feature in self.features:
            if feature is None or feature.shape[-2] != feature.shape[-1]:
                raise RuntimeError('Run square-letterboxed native inference before ROI pooling')
            pooled = roi_align(feature.float(), [coordinates], output_size=3,
                spatial_scale=feature.shape[-1] / self.image_size, aligned=True).mean((-1, -2))
            values.append(pooled)
        return torch.cat(values, -1).cpu()

    def close(self):
        for hook in self.hooks:
            hook.remove()

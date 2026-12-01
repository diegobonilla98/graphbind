from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol
import time
import math
import numpy as np
from PIL import Image
from pydantic import Field, field_validator
from .image_data import image_sha256
from .schema import StrictModel


UNIDENTIFIED_LABEL = "unknow"


def pixel_valid_box(box: tuple[float,float,float,float], width: int, height: int) -> tuple[float,float,float,float]:
    if not all(math.isfinite(x) for x in box):raise ValueError('Detector emitted non-finite geometry')
    x1,y1,x2,y2=[max(0.,min(1.,x)) for x in box]
    if x1>=x2:
        pixel=max(0,min(width-1,math.floor(x1*width)));x1,x2=pixel/width,(pixel+1)/width
    if y1>=y2:
        pixel=max(0,min(height-1,math.floor(y1*height)));y1,y2=pixel/height,(pixel+1)/height
    return x1,y1,x2,y2


class RegionOrigin(StrictModel):
    model: str
    label: str
    score: float = Field(ge=0, allow_inf_nan=False)
    box: tuple[float, float, float, float]


class DiscoveredRegion(StrictModel):
    id: str
    label: str = Field(default=UNIDENTIFIED_LABEL, min_length=1)
    box: tuple[float, float, float, float]
    origins: list[RegionOrigin] = Field(min_length=1)

    @field_validator("box")
    @classmethod
    def normalized_box(cls, value):
        x1, y1, x2, y2 = value
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("Discovery boxes must be finite normalized xyxy with positive area")
        return value


@dataclass(frozen=True)
class MergeConfig:
    duplicate_iou: float = 0.80
    nested_intersection_over_smaller: float = 0.98
    nested_max_area_ratio: float = 0.95

    def __post_init__(self):
        if not all(0 < x <= 1 for x in asdict(self).values()):
            raise ValueError("Region merge thresholds must be in (0,1]")


def merge_regions(regions: list[DiscoveredRegion], config: MergeConfig = MergeConfig()) -> list[DiscoveredRegion]:
    def priority(region):
        return (region.label != UNIDENTIFIED_LABEL, max(origin.score for origin in region.origins))

    kept, boxes = [], []
    for region in sorted(regions, key=priority, reverse=True):
        if not region.origins:
            raise ValueError("Each discovered region must retain its model provenance")
        duplicate = None
        if boxes:
            existing, candidate = np.asarray(boxes), np.asarray(region.box)
            intersection = np.maximum(0, np.minimum(existing[:, 2:], candidate[2:]) - np.maximum(existing[:, :2], candidate[:2])).prod(-1)
            areas = (existing[:, 2:] - existing[:, :2]).prod(-1)
            area = (candidate[2:] - candidate[:2]).prod()
            smaller = np.minimum(areas, area)
            iou = intersection / (areas + area - intersection).clip(min=1e-12)
            nested = (intersection / smaller.clip(min=1e-12) >= config.nested_intersection_over_smaller)
            nested &= smaller / np.maximum(areas, area) < config.nested_max_area_ratio
            eligible = (iou >= config.duplicate_iou) & ~nested
            if eligible.any():
                duplicate = int(np.where(eligible, iou, -1).argmax())
        if duplicate is None:
            kept.append(region.model_copy(deep=True))
            boxes.append(region.box)
        else:
            kept[duplicate].origins.extend(origin.model_copy(deep=True) for origin in region.origins)
    for i, region in enumerate(kept):
        region.id = f"r{i:04d}"
    return kept


def region_graph(regions: list[DiscoveredRegion]) -> dict:
    return {"nodes": [{"id": r.id, "label": r.label, "attributes": []} for r in regions], "edges": []}


def relabel_regions(regions: list[DiscoveredRegion], labels: dict[str, str]) -> list[DiscoveredRegion]:
    ids = {r.id for r in regions}
    if set(labels) - ids:
        raise ValueError("Label update refers to a region that does not exist")
    result = []
    for region in regions:
        label = labels.get(region.id, region.label).strip()
        if not label:
            raise ValueError("An unidentified region must retain 'unknow'; it cannot be deleted by an empty label")
        result.append(region.model_copy(update={"label": label}, deep=True))
    return result


class DiscoveryBackend(Protocol):
    name: str
    provenance: dict

    def predict(self, image: Image.Image) -> list[DiscoveredRegion]: ...


class RegionDiscovery:
    def __init__(self, yolo: DiscoveryBackend, pfrpn: DiscoveryBackend, merge: MergeConfig = MergeConfig(), parallel=True):
        self.backends, self.merge, self.parallel = (yolo, pfrpn), merge, parallel
        self.pool = ThreadPoolExecutor(max_workers=2) if parallel else None

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True)

    def discover(self, path: str | Path) -> dict:
        start = time.perf_counter()
        digest = image_sha256(path)
        with Image.open(path) as image:
            image = image.convert("RGB").copy()
        if self.pool:
            futures = [self.pool.submit(backend.predict, image) for backend in self.backends]
            results = [future.result() for future in futures]
        else:
            results = [backend.predict(image) for backend in self.backends]
        detected = time.perf_counter()
        merged = merge_regions([region for result in results for region in result], self.merge)
        record = {"image_path": str(Path(path).resolve()), "image_sha256": digest,
                "image_size": list(image.size), "regions": [r.model_dump() for r in merged],
                "graph": region_graph(merged),
                "counts": {**{b.name: len(r) for b, r in zip(self.backends, results)}, "merged": len(merged),
                           "unidentified": sum(r.label == UNIDENTIFIED_LABEL for r in merged)},
                "timing": {"decode_and_models_seconds": detected - start},
                "provenance": {"backends": [b.provenance for b in self.backends], "merge": asdict(self.merge),
                               "parallel": self.parallel, "unidentified_label": UNIDENTIFIED_LABEL}}
        record["timing"]["end_to_end_seconds"] = time.perf_counter() - start
        return record

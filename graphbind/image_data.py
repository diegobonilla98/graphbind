from __future__ import annotations
from pathlib import Path
from typing import Literal
import hashlib
import json
from pydantic import Field
from .schema import Node, SceneGraph, StrictModel, Vocabulary, normalized_label


class ImageSource(StrictModel):
    id: str
    image_path: str
    source_group: str
    split: Literal["train", "val", "test"]
    proposals: list[Node] = Field(default_factory=list)
    legacy_draft: str | None = None


class ImageGraphExample(StrictModel):
    id: str
    image_path: str
    source_group: str
    split: Literal["train", "val", "test"]
    graph: SceneGraph
    review_status: Literal["unreviewed", "approved", "rejected"] = "unreviewed"
    provenance: dict = Field(default_factory=dict)


def atomic_json(path: str | Path, value: dict | list):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_image_rows(path: str | Path, schema=ImageGraphExample) -> list:
    path = Path(path).resolve()
    rows, ids = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = schema.model_validate_json(line)
        if row.id in ids:
            raise ValueError(f"Duplicate image ID at {path}:{number}: {row.id}")
        ids.add(row.id)
        image = Path(row.image_path)
        image = image if image.is_absolute() else path.parent / image
        if not image.is_file():
            raise FileNotFoundError(image)
        row.image_path = str(image.resolve())
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty image manifest: {path}")
    return rows


def write_image_rows(path: str | Path, rows: list):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def image_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_image_splits(rows: list[ImageGraphExample | ImageSource]):
    observed = {}
    hashes = {}
    for row in rows:
        if row.image_path not in hashes:
            hashes[row.image_path] = image_sha256(row.image_path)
        for key in [("id", row.id), ("family", row.source_group), ("bytes", hashes[row.image_path])]:
            if key in observed and observed[key] != row.split:
                raise ValueError(f"Image split leakage: {key}")
            observed[key] = row.split


def validate_image_graph(graph: SceneGraph, vocabulary: Vocabulary, max_nodes: int):
    if len(graph.nodes) > max_nodes:
        raise ValueError(f"Graph has {len(graph.nodes)} nodes, exceeding max_nodes={max_nodes}")
    for node in graph.nodes:
        if normalized_label(node.label) not in vocabulary.objects[2:]:
            raise ValueError(f"Object outside the fixed ontology: {node.label}")
        for value in node.attributes + node.absent_attributes:
            vocabulary.attribute_id(value)
    for edge in graph.edges:
        vocabulary.predicate_id(edge.predicate)

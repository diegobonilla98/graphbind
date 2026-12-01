from pathlib import Path
import hashlib
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
from .schema import Example, Vocabulary


def read_examples(path: str | Path) -> list[Example]:
    path = Path(path).resolve()
    rows = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        example = Example.model_validate_json(line)
        if example.id in seen:
            raise ValueError(f"Duplicate ID at {path}:{line_number}")
        seen.add(example.id)
        image_path = Path(example.image_path)
        if not image_path.is_absolute():
            image_path = (path.parent / image_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        example.image_path = str(image_path)
        rows.append(example)
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def write_examples(examples: list[Example], path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(e.model_dump_json() + "\n" for e in examples), encoding="utf-8")


def validate_split(train: list[Example], val: list[Example], check_hashes: bool = True):
    for name, extractor in [
        ("IDs", lambda x: x.id),
        ("positive groups", lambda x: x.group_id),
        ("source groups", lambda x: x.source_group),
        ("image paths", lambda x: str(Path(x.image_path).resolve())),
    ]:
        first = {extractor(x) for x in train} - {None}
        second = {extractor(x) for x in val} - {None}
        overlap = first & second
        if overlap:
            raise ValueError(f"Train/validation leakage in {name}: {list(overlap)[:3]}")
    if check_hashes:
        def hashes(examples):
            return {hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in {x.image_path for x in examples}}
        if hashes(train) & hashes(val):
            raise ValueError("Identical image bytes occur in train and validation")


def audit_vocabulary(examples: list[Example], vocabulary: Vocabulary, max_nodes: int) -> dict:
    count, unknown = 0, 0
    for example in examples:
        graphs = [example.image_graph, example.text_graph] + [n.graph for n in example.negatives if n.verified]
        for graph in graphs:
            if len(graph.nodes) > max_nodes:
                raise ValueError(f"{example.id} has more than {max_nodes} graph nodes")
            for node in graph.nodes:
                count += 1
                unknown += vocabulary.object_id(node.label) == 1
                for attribute in node.attributes + node.absent_attributes:
                    vocabulary.attribute_id(attribute)
            for edge in graph.edges:
                vocabulary.predicate_id(edge.predicate)
    return {"nodes": count, "unknown_objects": unknown, "unknown_object_fraction": unknown / max(1, count)}


class GraphDataset(Dataset):
    def __init__(self, examples: list[Example]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class GraphCollator:
    def __init__(self, backbone, max_negatives_per_example: int = 1):
        self.backbone = backbone
        self.max_negatives = max_negatives_per_example

    def __call__(self, examples: list[Example]):
        images = []
        for example in examples:
            with Image.open(example.image_path) as image:
                images.append(image.convert("RGB").copy())
        negative_captions, negative_graphs, owners = [], [], []
        for i, example in enumerate(examples):
            accepted = [n for n in example.negatives if n.verified][:self.max_negatives]
            for negative in accepted:
                owners.append(i)
                negative_captions.append(negative.text)
                negative_graphs.append(negative.graph)
        return {
            "images": self.backbone.prepare_images(images),
            "texts": self.backbone.prepare_text([e.caption for e in examples]),
            "image_graphs": [e.image_graph for e in examples],
            "text_graphs": [e.text_graph for e in examples],
            "groups": [e.group_id for e in examples],
            "ids": [e.id for e in examples],
            "negative_texts": self.backbone.prepare_text(negative_captions) if negative_captions else None,
            "negative_graphs": negative_graphs,
            "negative_owners": torch.tensor(owners, dtype=torch.long),
        }

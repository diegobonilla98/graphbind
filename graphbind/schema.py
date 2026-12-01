from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import hashlib
import json
import re
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Node(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    label: str = Field(min_length=1, max_length=96)
    attributes: list[str] = Field(default_factory=list)
    absent_attributes: list[str] = Field(default_factory=list)
    attributes_complete: bool = False
    box: tuple[float, float, float, float] | None = None

    @field_validator("label")
    @classmethod
    def reject_null_label(cls, value):
        if value.strip().lower() == "<null>" or not value.strip():
            raise ValueError("Null is a padding symbol, not a graph entity")
        return value

    @field_validator("box")
    @classmethod
    def valid_box(cls, value):
        if value is not None:
            x1, y1, x2, y2 = value
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError("box must be normalized xyxy with positive area")
        return value

    @model_validator(mode="after")
    def attributes_disjoint(self):
        if set(self.attributes) & set(self.absent_attributes):
            raise ValueError("An attribute cannot be both present and absent")
        return self


class Edge(StrictModel):
    source: str
    target: str
    predicate: str
    status: Literal["present", "absent", "uncertain"] = "present"


class SceneGraph(StrictModel):
    nodes: list[Node]
    edges: list[Edge] = Field(default_factory=list)
    nodes_complete: bool = False
    edges_complete: bool = False

    @model_validator(mode="after")
    def valid_structure(self):
        ids = [node.id for node in self.nodes]
        id_set = set(ids)
        if len(ids) != len(id_set):
            raise ValueError("Node IDs must be unique")
        seen = set()
        for edge in self.edges:
            if edge.source not in id_set or edge.target not in id_set:
                raise ValueError("Edge endpoint does not exist")
            if edge.source == edge.target:
                raise ValueError("Self relations are not supported in this schema")
            key = (edge.source, edge.target, edge.predicate)
            if key in seen:
                raise ValueError("Duplicate or contradictory edge")
            seen.add(key)
        return self

    def symbols_only(self) -> SceneGraph:
        return SceneGraph(
            nodes=[Node(id=n.id, label=n.label, attributes=sorted(set(n.attributes))) for n in self.nodes],
            edges=[e.model_copy() for e in self.edges if e.status == "present"],
        )


class NegativeCaption(StrictModel):
    text: str
    graph: SceneGraph
    verified: bool
    edit_type: str = "relation"


class Example(StrictModel):
    id: str
    image_path: str
    caption: str
    group_id: str
    image_graph: SceneGraph
    text_graph: SceneGraph
    negatives: list[NegativeCaption] = Field(default_factory=list)
    source_group: str | None = None
    provenance: dict = Field(default_factory=dict)


def normalized_label(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower()).replace("_", " ")


@dataclass(frozen=True)
class Vocabulary:
    objects: tuple[str, ...]
    attributes: tuple[str, ...]
    predicates: tuple[str, ...]
    inverse_pairs: tuple[tuple[str, str], ...] = ()
    symmetric_predicates: tuple[str, ...] = ()
    acyclic_predicates: tuple[str, ...] = ()

    def __post_init__(self):
        if self.objects[:2] != ("<null>", "<unknown>"):
            raise ValueError("First object labels must be <null> and <unknown>")
        for labels in [self.objects, self.attributes, self.predicates]:
            if len(labels) != len(set(labels)) or not labels:
                raise ValueError("Vocabulary groups must be nonempty and unique")
        for label in self.symmetric_predicates + self.acyclic_predicates:
            if label not in self.predicates:
                raise ValueError(f"Unknown predicate rule: {label}")
        for first, second in self.inverse_pairs:
            if first not in self.predicates or second not in self.predicates:
                raise ValueError("Inverse rules must use known predicates")

    def object_id(self, label: str) -> int:
        name = normalized_label(label)
        return self.objects.index(name) if name in self.objects else 1

    def attribute_id(self, label: str) -> int:
        name = normalized_label(label)
        if name not in self.attributes:
            raise ValueError(f"Out-of-vocabulary attribute: {label}")
        return self.attributes.index(name)

    def predicate_id(self, label: str) -> int:
        name = normalized_label(label)
        if name not in self.predicates:
            raise ValueError(f"Out-of-vocabulary predicate: {label}")
        return self.predicates.index(name)

    def as_dict(self) -> dict:
        return {key: list(getattr(self, key)) for key in self.__dataclass_fields__}

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data = {k: tuple(tuple(v) if isinstance(v, list) else v for v in values) for k, values in data.items()}
        return cls(**data)

    @classmethod
    def from_examples(cls, examples: list[Example]):
        objects, attributes, predicates = set(), set(), set()
        for example in examples:
            graphs = [example.image_graph, example.text_graph] + [n.graph for n in example.negatives if n.verified]
            for graph in graphs:
                for node in graph.nodes:
                    objects.add(normalized_label(node.label))
                    attributes.update(normalized_label(x) for x in node.attributes + node.absent_attributes)
                predicates.update(normalized_label(e.predicate) for e in graph.edges)
        inverse_candidates = [("left of", "right of"), ("above", "below"), ("in front of", "behind")]
        return cls(
            ("<null>", "<unknown>", *sorted(objects - {"<null>", "<unknown>"})),
            tuple(sorted(attributes)) or ("unspecified",),
            tuple(sorted(predicates)) or ("related to",),
            tuple((a, b) for a, b in inverse_candidates if a in predicates and b in predicates),
            tuple(p for p in ["touching", "near"] if p in predicates),
            tuple(p for p in ["part of"] if p in predicates),
        )

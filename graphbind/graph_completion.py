from __future__ import annotations
from collections import Counter
from pathlib import Path
import hashlib
import json
from pydantic import Field, field_validator, model_validator
from .annotation_client import StructuredImageTeacher
from .discovery import DiscoveredRegion
from .image_data import image_sha256
from .schema import StrictModel


PIPELINE_VERSION = 1


class CompletedNode(StrictModel):
    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    attributes: list[str]
    region_ids: list[str]
    box: tuple[float, float, float, float]

    @field_validator("box")
    @classmethod
    def normalized_box(cls, value):
        return DiscoveredRegion.normalized_box(value)

    @field_validator("label")
    @classmethod
    def nonempty_label(cls, value):
        if not value.strip() or value.lower() in {"absent", "uncertain", "unknown", "null", "<null>"}:
            raise ValueError("Use a visible category or literal 'unknow'; never a deletion/status label")
        return value.strip()


class CompletedEdge(StrictModel):
    source: str
    target: str
    predicate: str = Field(min_length=1)


class CompletedGraph(StrictModel):
    nodes: list[CompletedNode]
    edges: list[CompletedEdge]
    description: str

    @model_validator(mode="after")
    def structure(self):
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("Graph node IDs must be unique")
        seen = set()
        for edge in self.edges:
            if edge.source not in ids or edge.target not in ids:
                raise ValueError("Relation refers to a missing node")
            if edge.source == edge.target:
                raise ValueError("Self relations are forbidden")
            triple = (edge.source, edge.target, edge.predicate)
            if triple in seen:
                raise ValueError("Repeated relation triple")
            seen.add(triple)
        return self

    def symbols_only(self) -> dict:
        return {"nodes": [{"id": n.id, "label": n.label, "attributes": n.attributes} for n in self.nodes],
                "edges": [e.model_dump() for e in self.edges]}


def validate_coverage(graph: CompletedGraph, regions: list[DiscoveredRegion]):
    expected = Counter(r.id for r in regions)
    actual = Counter(r for node in graph.nodes for r in node.region_ids)
    if expected != actual:
        missing = list((expected - actual).elements())
        extra = list((actual - expected).elements())
        raise ValueError(f"Every input region must be accounted for exactly once; missing={missing[:20]}, extra/repeated={extra[:20]}")
    if not graph.nodes:
        raise ValueError("Empty completed graph")


def completion_prompt(record: dict) -> str:
    regions = [DiscoveredRegion.model_validate(r) for r in record["regions"]]
    proposals = []
    for region in regions:
        proposals.append({"id": region.id, "label": region.label,
            "xyxy_normalized": [round(x, 5) for x in region.box],
            "detector_hypotheses": [{"model": o.model, "label": o.label, "score": round(o.score, 5),
                "xyxy_normalized": [round(x, 5) for x in o.box]} for o in region.origins]})
    return (
        "Build a detailed grounded scene graph from the attached ORIGINAL IMAGE and these fallible region proposals. "
        "The image is evidence; detector names and scores are hypotheses to correct. Inspect the whole image. "
        "Use natural category names, no fixed ontology or node limit. Separate category from attributes. "
        "Include objects, visible parts (heads, eyes, legs, leaves, petals, stems, handles), surfaces, materials, "
        "textures, colors, patterns, containers, background and visible spatial/functional relationships. "
        "Correct wrong specific names to the best visually supported category; avoid blindly trusting confident detections. "
        "Every input region ID MUST occur in exactly one node's region_ids. Do not drop a region because it is small, "
        "hard to identify, background, or uninteresting. If identification fails, retain a node labeled exactly 'unknow'. "
        "Multiple boxes may describe the SAME physical entity: assign these duplicate region IDs to one canonical node. "
        "Only combine boxes when they truly refer to the same entity. A whole animal, its head, eye and leg are distinct "
        "nodes connected with 'part of', even when nested. Never merge different instances just because labels match. "
        "For a crop spanning multiple entities use a descriptive region category (e.g. vegetation or food arrangement) "
        "and connect constituent entities when appropriate. Retain its ID. Do not treat every overlapping window as a new animal. "
        "Add important visible entities/parts missed by proposals, with empty region_ids and a tight normalized xyxy box. "
        "All nodes need a visible normalized xyxy box relative to the full image; correct proposal boxes when needed. "
        "Coordinates have origin at top-left: x increases right, y down. "
        "Scores are model-specific, not comparable: PF-RPN native 'both' scores may exceed 1 and are NOT probabilities. "
        "Give every node useful visibly supported attributes, including clear colors/material/pattern. "
        "Edges are affirmative directed facts only; source is subject, target is object. "
        "'part of': part -> whole; 'in': content -> container; 'contains': container -> content; "
        "'on': supported entity -> supporting surface. Preserve multiple predicates per ordered pair, no self edges. "
        "Do not invent hidden interactions or make all pairs adjacent. Do not output absent, unknown, uncertain statuses "
        "or negative facts. Missing attributes/relations do not mean negatives. Keep every region through region_ids. "
        "Description should summarize the visible scene without making claims beyond the image. "
        "Return the complete graph, not a list of suggested edits.\n"
        + json.dumps({"pipeline_version": PIPELINE_VERSION, "image_size_pixels": record["image_size"],
            "coordinate_format": "xyxy normalized to original image", "proposals": proposals}, separators=(",", ":"))
    )


def complete_discovery(record: dict, teacher: StructuredImageTeacher, reviewer: StructuredImageTeacher | None = None) -> dict:
    if image_sha256(record["image_path"]) != record["image_sha256"]:
        raise ValueError("Discovery image bytes changed; rerun discovery before labeling")
    regions = [DiscoveredRegion.model_validate(r) for r in record["regions"]]
    prompt = completion_prompt(record)
    draft, generation = teacher.generate(prompt, CompletedGraph, record["image_path"])
    validate_coverage(draft, regions)
    initial = draft.model_dump()
    review = None
    if reviewer is not None:
        audit = prompt + (
            "\nVISUAL REVIEW: Correct this draft independently against the original image. "
            "Check incorrect detector label anchoring, missing parts/attributes, duplicate physical instances, "
            "part-whole distinctions, excessive merging of different parts, and relation directions. "
            "Return the complete improved graph and retain every input region ID exactly once. Draft:\n"
        ) + draft.model_dump_json()
        draft, review = reviewer.generate(audit, CompletedGraph, record["image_path"])
        validate_coverage(draft, regions)
    return {"image_path": record["image_path"], "image_sha256": record["image_sha256"],
        "annotation": draft.model_dump(), "graph": draft.symbols_only(),
        "regions": record["regions"], "initial_annotation": initial,
        "provenance": {"pipeline_version": PIPELINE_VERSION,
            "discovery_sha256": hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest(),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "generation": generation, "review": review, "review_status": "unreviewed_by_human",
            "region_coverage": len(regions), "discovery": record["provenance"]}}

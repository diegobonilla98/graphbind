import hashlib
from pathlib import Path
import pytest
from PIL import Image
from graphbind.graph_completion import CompletedGraph, complete_discovery, completion_prompt, validate_coverage
from graphbind.discovery import DiscoveredRegion, RegionOrigin


def discovery(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (32, 32), "green").save(path)
    regions = []
    for i, label in enumerate(["resin", "unknow"]):
        box = (0.1, 0.1, 0.9, 0.9)
        regions.append(DiscoveredRegion(id=f"r{i}", label=label, box=box,
            origins=[RegionOrigin(model="detector", label=label, score=1.1, box=box)]))
    return {"image_path": str(path), "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "image_size": [32, 32], "regions": [r.model_dump() for r in regions], "provenance": {"test": True}}


def graph():
    return CompletedGraph.model_validate({"description": "A tree.", "nodes": [
        {"id": "tree", "label": "tree", "attributes": ["green"], "region_ids": ["r0", "r1"], "box": [0.1, 0.1, 0.9, 0.9]},
        {"id": "leaf", "label": "leaf", "attributes": ["green"], "region_ids": [], "box": [0.2, 0.2, 0.3, 0.3]}],
        "edges": [{"source": "leaf", "target": "tree", "predicate": "part of"},
            {"source": "leaf", "target": "tree", "predicate": "on"}]})


def test_completion_preserves_all_candidates_when_semantically_merging(tmp_path):
    record = discovery(tmp_path)
    regions = [DiscoveredRegion.model_validate(r) for r in record["regions"]]
    completed = graph()
    validate_coverage(completed, regions)
    symbols = completed.symbols_only()
    assert len(symbols["edges"]) == 2
    assert set(symbols["nodes"][0]) == {"id", "label", "attributes"}
    assert symbols["edges"][0] == {"source": "leaf", "target": "tree", "predicate": "part of"}
    completed.nodes[0].region_ids = ["r0"]
    with pytest.raises(ValueError, match="missing=.*r1"):
        validate_coverage(completed, regions)
    completed.nodes[0].region_ids = ["r0", "r1", "r1"]
    with pytest.raises(ValueError, match="extra/repeated"):
        validate_coverage(completed, regions)


def test_prompt_supplies_all_native_proposals_without_fixed_ontology(tmp_path):
    record = discovery(tmp_path)
    prompt = completion_prompt(record)
    assert '"id":"r0"' in prompt and '"id":"r1"' in prompt
    assert '"score":1.1' in prompt and '"label":"resin"' in prompt
    assert '"image_size_pixels":[32,32]' in prompt
    assert "Use natural category names, no fixed ontology or node limit" in prompt


def test_image_generation_and_review_keep_grounding_outside_graph(tmp_path):
    record = discovery(tmp_path)

    class Teacher:
        def __init__(self):
            self.prompts = []

        def generate(self, prompt, schema, image_path):
            assert image_path == record["image_path"]
            assert schema is CompletedGraph
            self.prompts.append(prompt)
            return graph(), {"cache_key": str(len(self.prompts))}

    teacher = Teacher()
    result = complete_discovery(record, teacher, teacher)
    assert len(teacher.prompts) == 2 and "VISUAL REVIEW" in teacher.prompts[1]
    assert result["provenance"]["region_coverage"] == 2
    assert result["regions"] == record["regions"]
    assert result["graph"] == graph().symbols_only()
    Path(record["image_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="bytes changed"):
        complete_discovery(record, teacher)


def test_completed_graph_rejects_broken_edges_and_retains_unknow():
    data = graph().model_dump()
    data["nodes"][1]["label"] = "unknow"
    assert CompletedGraph.model_validate(data).symbols_only()["nodes"][1]["label"] == "unknow"
    data["edges"][0]["target"] = "missing"
    with pytest.raises(ValueError, match="missing node"):
        CompletedGraph.model_validate(data)
    data["edges"][0]["target"] = "leaf"
    with pytest.raises(ValueError, match="Self relations"):
        CompletedGraph.model_validate(data)

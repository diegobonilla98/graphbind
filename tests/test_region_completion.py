from pathlib import Path
import pytest
from PIL import Image
from graphbind.discovery import DiscoveredRegion, RegionOrigin
from graphbind.graph_completion import CompletedGraph
from graphbind.region_completion import RegionCompletion, assemble_graph, constrain_aliases, crop_sheet, validate_region_batch


def region(id_, box):
    return DiscoveredRegion(id=id_, box=box, origins=[RegionOrigin(model="pf", label="unknow", score=1.1, box=box)])


def anchors():
    return CompletedGraph.model_validate({"nodes": [{"id": "a_tree", "label": "tree", "attributes": ["green"],
        "region_ids": [], "box": [0.1, 0.1, 0.9, 0.9]}], "edges": [], "description": "A tree."})


def test_parts_cannot_collapse_into_whole_through_aliasing():
    small = region("r1", (0.2, 0.2, 0.3, 0.3))
    batch = RegionCompletion.model_validate({"regions": [{"id": "r1", "label": "tree", "attributes": [], "alias_id": "a_tree"}], "edges": []})
    with pytest.raises(ValueError, match="IoU"):
        validate_region_batch(batch, [small], anchors())
    kept, rejected = constrain_aliases(batch, [small], anchors())
    assert kept.regions[0].alias_id is None
    assert rejected[0]["region_id"] == "r1"
    assert batch.regions[0].alias_id == "a_tree"
    validate_region_batch(kept, [small], anchors())
    batch.regions[0].alias_id = None
    batch.regions[0].label = "leaf"
    validate_region_batch(batch, [small], anchors())
    batch.regions.append(batch.regions[0])
    with pytest.raises(ValueError, match="exactly once"):
        validate_region_batch(batch, [small], anchors())


def test_assembly_keeps_unknowns_parts_and_duplicate_provenance():
    regions = [region("r0", (0.1, 0.1, 0.9, 0.9)), region("r1", (0.2, 0.2, 0.3, 0.3)),
        region("r2", (0.4, 0.4, 0.5, 0.5))]
    batch = RegionCompletion.model_validate({"regions": [
        {"id": "r0", "label": "tree", "attributes": ["brown"], "alias_id": "a_tree"},
        {"id": "r1", "label": "leaf", "attributes": ["green"], "alias_id": None},
        {"id": "r2", "label": "unknow", "attributes": ["small"], "alias_id": None}],
        "edges": [{"source": "r1", "target": "a_tree", "predicate": "part of"},
            {"source": "r0", "target": "a_tree", "predicate": "same entity as"}]})
    validate_region_batch(batch, regions, anchors())
    graph = assemble_graph(anchors(), [batch], regions)
    assert len(graph.nodes) == 3
    assert graph.nodes[0].region_ids == ["r0"]
    assert graph.nodes[0].attributes == ["brown", "green"]
    assert graph.nodes[-1].label == "unknow"
    assert graph.symbols_only()["edges"] == [{"source": "r1", "target": "a_tree", "predicate": "part of"}]


def test_numbered_crop_sheet_keeps_source_coordinates(tmp_path):
    path = tmp_path / "original.png"
    Image.new("RGB", (64, 48), "blue").save(path)
    output = tmp_path / "sheet.png"
    crop_sheet(str(path), [region("r0", (0.1, 0.1, 0.9, 0.9))], output)
    with Image.open(output) as sheet:
        assert sheet.size == (1024, 1024)
        assert sheet.getpixel((60, 530)) == (0, 0, 255)


def test_subpixel_region_gets_a_pixel_crop_without_disappearing(tmp_path):
    path=tmp_path/'source.png'
    Image.new('RGB',(16,16),'red').save(path)
    candidate=region('tiny',(0.10001,0.10001,0.10002,0.10002))
    output=tmp_path/'sheet.png'
    crop_sheet(str(path),[candidate],output)
    with Image.open(output) as image:
        assert image.getpixel((64,550))==(255,0,0)

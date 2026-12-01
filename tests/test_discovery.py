from pathlib import Path
import pytest
from PIL import Image
from graphbind.discovery import DiscoveredRegion, RegionDiscovery, RegionOrigin, merge_regions, region_graph, relabel_regions


def region(id_, box, label="unknow", model="pf-rpn", score=0.5):
    return DiscoveredRegion(id=id_, label=label, box=box, origins=[RegionOrigin(model=model, label=label, score=score, box=box)])


def test_duplicate_merge_preserves_nested_regions_and_unknowns():
    large = region("a", (0.1, 0.1, 0.9, 0.9), "tree", "yoloe", 0.7)
    duplicate = region("b", (0.101, 0.1, 0.901, 0.9), score=0.99)
    nested = region("c", (0.12, 0.12, 0.88, 0.88))
    small = region("d", (0.3, 0.3, 0.35, 0.35))
    separate = region("e", (0.92, 0.1, 0.99, 0.2))
    merged = merge_regions([duplicate, large, nested, small, separate])
    assert len(merged) == 4
    assert merged[0].label == "tree" and len(merged[0].origins) == 2
    assert sum(r.label == "unknow" for r in merged) == 3
    assert {r.box for r in merged} == {large.box, nested.box, small.box, separate.box}
    assert [r.id for r in merged] == ["r0000", "r0001", "r0002", "r0003"]


def test_conflicting_detector_names_are_retained_as_provenance():
    first = region("a", (0.1, 0.1, 0.5, 0.5), "bread", "yoloe", 0.8)
    second = region("b", (0.1, 0.1, 0.5, 0.5), "resin", "yoloe", 0.7)
    merged = merge_regions([first, second])
    assert len(merged) == 1
    assert {o.label for o in merged[0].origins} == {"bread", "resin"}
    assert region_graph(merged) == {"nodes": [{"id": "r0000", "label": "bread", "attributes": []}], "edges": []}


def test_relabeling_never_drops_unidentified_regions():
    inputs = [region("r1", (0.1, 0.1, 0.2, 0.2)), region("r2", (0.3, 0.3, 0.4, 0.4))]
    output = relabel_regions(inputs, {"r1": "leaf"})
    assert [r.label for r in output] == ["leaf", "unknow"]
    assert [r.box for r in output] == [r.box for r in inputs]
    with pytest.raises(ValueError, match="cannot be deleted"):
        relabel_regions(inputs, {"r1": ""})


@pytest.mark.parametrize("parallel", [False, True])
def test_both_discovery_branches_are_required_and_merged(tmp_path, parallel):
    path = tmp_path / "image.png"
    Image.new("RGB", (16, 16), "white").save(path)

    class Backend:
        def __init__(self, name, regions):
            self.name, self.regions, self.provenance = name, regions, {"name": name}

        def predict(self, image):
            assert image.size == (16, 16)
            return self.regions

    yolo = Backend("yolo", [region("a", (0.1, 0.1, 0.9, 0.9), "tree", "yolo")])
    pf = Backend("pf", [region("b", (0.2, 0.2, 0.4, 0.4))])
    pipeline = RegionDiscovery(yolo, pf, parallel=parallel)
    try:
        result = pipeline.discover(path)
    finally:
        pipeline.close()
    assert result["counts"] == {"yolo": 1, "pf": 1, "merged": 2, "unidentified": 1}
    assert len(result["graph"]["nodes"]) == 2
    assert "score" not in str(result["graph"])


def test_discovery_does_not_apply_the_old_32_node_cap():
    inputs = [region(str(i), (i / 100, 0., (i + 0.5) / 100, 0.01)) for i in range(80)]
    merged = merge_regions(inputs)
    assert len(merged) == len(region_graph(merged)["nodes"]) == 80


def test_native_proposal_score_need_not_be_a_probability():
    candidate = region("p", (0.1, 0.1, 0.2, 0.2), score=1.1)
    assert merge_regions([candidate])[0].origins[0].score == 1.1
    with pytest.raises(ValueError):
        region("bad", (0.1, 0.1, 0.2, 0.2), score=float("nan"))


def test_collapsed_detector_geometry_keeps_a_pixel_without_discarding_proposal():
    from graphbind.discovery import pixel_valid_box
    original=(1.,.5,1.,.5)
    repaired=pixel_valid_box(original,100,200)
    assert repaired==(.99,.5,1.,.505)
    candidate=DiscoveredRegion(id='edge',box=repaired,origins=[RegionOrigin(model='pf',label='unknow',score=1.1,box=original)])
    assert candidate.origins[0].box==original and candidate.label=='unknow'
    with pytest.raises(ValueError,match='non-finite'):
        pixel_valid_box((float('nan'),0.,1.,1.),100,100)

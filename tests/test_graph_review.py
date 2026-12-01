import pytest
import torch
from graphbind.discrete import GraphBatch
from graphbind.graph_completion import CompletedGraph
from graphbind.graph_encoder import DirectedGraphEncoder
from graphbind.graph_review import FocusedCorrections, GraphCorrections, NodeCorrection, apply_corrections, review_animal_age_claims
from graphbind.schema import Edge, Node, SceneGraph, Vocabulary


def test_visual_corrections_preserve_region_identity_and_validate_directions():
    graph = CompletedGraph.model_validate({"description": "An animal near a branch.", "nodes": [
        {"id": "animal", "label": "giraffe", "attributes": ["juvenile", "spotted"], "region_ids": ["r1", "r2"], "box": [0., 0., 0.5, 1.]},
        {"id": "part", "label": "resin", "attributes": [], "region_ids": ["r3"], "box": [0.5, 0., 1., 1.]}],
        "edges": [{"source": "animal", "target": "part", "predicate": "eating"}]})
    corrections = GraphCorrections.model_validate({"node_updates": [
        {"id": "animal", "label": "giraffe", "attributes": ["spotted"]},
        {"id": "part", "label": "branch", "attributes": ["brown"]}],
        "remove_edges": [{"source": "animal", "target": "part", "predicate": "eating"}],
        "add_edges": [{"source": "part", "target": "animal", "predicate": "behind"}], "findings": []})
    output = apply_corrections(graph, corrections)
    assert output.nodes[0].region_ids == ["r1", "r2"] and output.nodes[0].box == graph.nodes[0].box
    assert output.nodes[0].attributes == ["spotted"]
    assert output.nodes[1].label == "branch" and output.nodes[1].region_ids == ["r3"]
    assert output.edges[0].source == "part"
    assert graph.nodes[0].attributes == ["juvenile", "spotted"]
    corrections.add_edges[0].target = "missing"
    with pytest.raises(ValueError, match="missing node"):
        apply_corrections(graph, corrections)


def test_repeated_category_instances_cannot_share_identity_membership():
    graph = CompletedGraph.model_validate({"description": "Two giraffes.", "nodes": [
        {"id": "A", "label": "giraffe", "attributes": [], "region_ids": ["r1"], "box": [0., 0., 0.4, 1.]},
        {"id": "B", "label": "giraffe", "attributes": [], "region_ids": ["r2"], "box": [0.6, 0., 1., 1.]},
        {"id": "head", "label": "head", "attributes": [], "region_ids": ["r3"], "box": [0.1, 0., 0.2, 0.2]}],
        "edges": []})
    data = {"node_updates": [], "remove_edges": [], "add_edges": [
        {"source": "A", "target": "B", "predicate": "left of"}], "findings": [], "instances": [
        {"canonical_id": "A", "whole_node_ids": ["A"], "part_node_ids": ["head"], "distinguishing_attributes": []},
        {"canonical_id": "B", "whole_node_ids": ["B"], "part_node_ids": [], "distinguishing_attributes": []}]}
    result = apply_corrections(graph, GraphCorrections.model_validate(data))
    assert {(e.source, e.target, e.predicate) for e in result.edges} == {("A", "B", "left of"), ("head", "A", "part of")}
    data["instances"][1]["part_node_ids"] = ["head"]
    with pytest.raises(ValueError, match="more than one identity"):
        apply_corrections(graph, GraphCorrections.model_validate(data))


def test_same_label_role_swap_changes_embedding_but_renaming_does_not(tiny_config):
    vocabulary = Vocabulary(("<null>", "<unknown>", "giraffe"), ("head raised", "head lowered"), ("left of", "right of"))
    graph = SceneGraph(nodes=[Node(id="A", label="giraffe", attributes=["head raised"]),
        Node(id="B", label="giraffe", attributes=["head lowered"])], edges=[Edge(source="A", target="B", predicate="left of")])
    renamed = SceneGraph(nodes=[Node(id="different_B", label="giraffe", attributes=["head lowered"]),
        Node(id="different_A", label="giraffe", attributes=["head raised"])], edges=[Edge(source="different_A", target="different_B", predicate="left of")])
    swapped = graph.model_copy(deep=True)
    swapped.edges[0].source, swapped.edges[0].target = "B", "A"
    torch.manual_seed(7)
    encoder = DirectedGraphEncoder(tiny_config, vocabulary).eval()
    batch = GraphBatch.from_graphs([graph, renamed, swapped], vocabulary, 4)
    with torch.no_grad():
        embeddings = encoder(batch)
    assert torch.allclose(embeddings[0], embeddings[1], atol=2e-6)
    assert not torch.allclose(embeddings[0], embeddings[2], atol=1e-5)


def test_focused_attribute_review_changes_properties_without_dropping_instances():
    node = {"id": "giraffe_B", "label": "giraffe", "attributes": ["juvenile", "spotted"],
        "region_ids": ["r12", "r13"], "box": [0.1,0.1,0.9,0.9]}
    record = {"image_path": "image.jpg", "annotation": {"nodes": [node], "edges": [], "description": "A giraffe."}}

    class Teacher:
        def generate(self, prompt, schema, image_path):
            assert schema is FocusedCorrections and image_path == "image.jpg"
            return FocusedCorrections(node_updates=[NodeCorrection(id="giraffe_B", label="giraffe", attributes=["spotted"])], findings=[]), {}

    result = review_animal_age_claims(record, Teacher())
    assert result["annotation"]["nodes"][0]["region_ids"] == ["r12", "r13"]
    assert result["graph"]["nodes"][0]["attributes"] == ["spotted"]
    assert record["annotation"]["nodes"][0]["attributes"] == ["juvenile", "spotted"]

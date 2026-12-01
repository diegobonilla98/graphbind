import pytest
import torch
from graphbind.config import TrainConfig
from graphbind.data import read_examples, validate_split, audit_vocabulary
from graphbind.evaluation import retrieval_metrics, two_by_two_metrics
from graphbind.losses import graph_supervision, multipositive_infonce
from graphbind.matching import match_graph
from graphbind.parser import GraphPrediction
from graphbind.schema import Edge, Node, SceneGraph, Vocabulary
from graphbind.toy import make_toy_dataset


def prediction(vocabulary):
    objects = torch.tensor([[[0., 0., 8., 0., 0.], [0., 0., 0., 8., 0.], [8., 0., 0., 0., 0.]]], requires_grad=True)
    return GraphPrediction(objects, torch.zeros(1, 3, 2, requires_grad=True), torch.zeros(1, 3, 3, 4, requires_grad=True), torch.zeros(1, 3, 4, requires_grad=True))


def test_unannotated_edges_are_not_negative(vocabulary):
    graph = SceneGraph(nodes=[Node(id="a", label="dog"), Node(id="b", label="cat")])
    pred = prediction(vocabulary)
    loss, details = graph_supervision(pred, [graph], vocabulary, False)
    loss.backward()
    assert details["known_edges"] == 0
    assert torch.equal(pred.relations.grad, torch.zeros_like(pred.relations))


def test_only_verified_edge_gets_supervision(vocabulary):
    graph = SceneGraph(nodes=[Node(id="a", label="dog"), Node(id="b", label="cat")], edges=[Edge(source="a", target="b", predicate="chases", status="present"), Edge(source="b", target="a", predicate="near", status="uncertain")])
    pred = prediction(vocabulary)
    loss, details = graph_supervision(pred, [graph], vocabulary, False)
    loss.backward()
    assert details["known_edges"] == 1
    assert pred.relations.grad[0, 0, 1, 0] < 0
    assert pred.relations.grad.count_nonzero() == 1


def test_absent_edge_is_negative(vocabulary):
    graph = SceneGraph(nodes=[Node(id="a", label="dog"), Node(id="b", label="cat")], edges=[Edge(source="a", target="b", predicate="chases", status="absent")])
    pred = prediction(vocabulary)
    loss, _ = graph_supervision(pred, [graph], vocabulary, False)
    loss.backward()
    assert pred.relations.grad[0, 0, 1, 0] > 0


def test_hungarian_respects_entity_labels(vocabulary, graph):
    graph = graph.model_copy(deep=True)
    graph.nodes.reverse()
    assignment = match_graph(prediction(vocabulary), 0, graph, vocabulary, False)
    mapping = dict(zip(assignment.target.tolist(), assignment.predicted.tolist()))
    assert mapping == {0: 1, 1: 0}


def test_multi_positive_no_false_negatives():
    z = torch.eye(2).repeat_interleave(2, 0)
    loss = multipositive_infonce(z, z, ["a", "a", "b", "b"], torch.tensor(4.0))
    assert float(loss) < 1e-5
    all_same = multipositive_infonce(z, z, ["a"] * 4, torch.tensor(0.0))
    assert all_same == 0


def test_retrieval_ties_do_not_create_success():
    vectors = torch.ones(4, 3)
    metrics = retrieval_metrics(vectors, vectors, list("abcd"))
    assert metrics["image_to_text_R@1"] == 0
    assert two_by_two_metrics(torch.ones(3, 2, 2))["group_accuracy"] == 0


def test_schema_rejects_invalid_edges():
    with pytest.raises(ValueError):
        SceneGraph(nodes=[Node(id="x", label="dog")], edges=[Edge(source="x", target="missing", predicate="near")])
    with pytest.raises(ValueError):
        Node(id="x", label="dog", box=(0.8, 0.1, 0.2, 0.5))


def test_toy_splits_and_vocabulary(tmp_path):
    make_toy_dataset(tmp_path, max_families=40, renderings=1)
    train, val, test = [read_examples(tmp_path / f"{name}.jsonl") for name in ["train", "val", "test"]]
    validate_split(train, val)
    validate_split(train, test)
    vocabulary = Vocabulary.load(tmp_path / "vocabulary.json")
    assert audit_vocabulary(val, vocabulary, 4)["unknown_objects"] == 0
    with pytest.raises(ValueError):
        validate_split(train, train)

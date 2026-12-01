import pytest
import torch
from graphbind.config import ModelConfig
from graphbind.schema import Edge, Node, SceneGraph, Vocabulary


torch.set_num_threads(1)


@pytest.fixture
def vocabulary():
    return Vocabulary(("<null>", "<unknown>", "dog", "cat", "grass"), ("red", "blue"), ("chases", "left of", "right of", "near"), (("left of", "right of"),), ("near",))


@pytest.fixture
def graph():
    return SceneGraph(nodes=[Node(id="dog_a", label="dog", attributes=["red"], box=(0.1, 0.2, 0.3, 0.5)), Node(id="cat_b", label="cat", attributes=["blue"], box=(0.6, 0.2, 0.8, 0.5))],
                      edges=[Edge(source="dog_a", target="cat_b", predicate="chases"), Edge(source="dog_a", target="cat_b", predicate="left of")], nodes_complete=True)


@pytest.fixture
def tiny_config():
    return ModelConfig(backbone="tiny", backbone_tuning="full", max_nodes=4, dim=32, heads=4, parser_layers=1, graph_layers=2, output_dim=32, semantic_initialization=False)

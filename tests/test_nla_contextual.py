from types import SimpleNamespace

import torch
from torch import nn

from graphbind.latent_graph_lm import VisualLatents
from graphbind.nla_contextual import ContextualGraphNLA, truncated_residual
from graphbind.relational_optimization import graph_communication_cost


def test_residual_capture_precedes_final_norm_and_restores_layer_stack():
    class Block(nn.Module):
        def forward(self,x):
            return x+1

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers=nn.ModuleList([Block(),Block(),Block()])

        def forward(self,x):
            for layer in self.layers:
                x=layer(x)
            return x*0

    model=Model()
    original=model.layers
    x=torch.zeros(1,3)
    with truncated_residual(model,2) as captured:
        assert torch.equal(model(x),x)
        assert torch.equal(captured[0],x+2)
    assert model.layers is original
    assert len(model.layers)==3
    assert len(model.layers[1]._forward_hooks)==0


def test_visual_bridge_uses_only_the_contextual_vector_and_fixed_grid():
    parser = ContextualGraphNLA.__new__(ContextualGraphNLA)
    parser.layer, parser.slots, parser.device = 30, 1, torch.device('cpu')
    embeddings = nn.Embedding(2, 2)
    parser.base = SimpleNamespace(get_input_embeddings=lambda: embeddings)
    weights = {
        'layer': 30, 'slots': 1, 'grid': 1, 'native_side': 2,
        'input_mean': torch.zeros(2), 'native_mean': torch.zeros(4, 2),
        'support': torch.eye(2), 'dual': torch.eye(2),
    }
    raw_image = torch.full((4, 2), float('nan'))
    template = VisualLatents({'image_grid_thw': torch.tensor([[1, 4, 4]])}, raw_image,
                             [raw_image] * 3, 'revision', 'private-photo', 'prompt', 2)
    parser.install_bridge(weights, template)
    vector = torch.tensor([[1., 2.]])
    a, same, other = parser.predicted_visual([vector, vector.clone(), torch.zeros_like(vector)])
    assert a.image_hash != template.image_hash
    assert torch.equal(a.pooled, vector.expand(4, 2))
    assert torch.equal(a.pooled, same.pooled)
    assert not torch.equal(a.pooled, other.pooled)
    assert all(torch.count_nonzero(level) == 0 for level in a.deepstack)


def test_failed_graph_cannot_improve_reconstruction_reward_by_abstaining():
    costs = torch.tensor([[2., 4., 1.], [1., 1., 1.], [2., 3., 4.]])
    invalid = torch.tensor([[False, False, True], [True, True, True], [False, False, False]])
    actual = graph_communication_cost(costs, invalid, 0.1)
    expected = torch.tensor([[2., 4., 4.1], [1.1, 1.1, 1.1], [2., 3., 4.]])
    torch.testing.assert_close(actual, expected)

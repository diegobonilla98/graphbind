import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .config import ModelConfig
from .discrete import GraphBatch
from .schema import Vocabulary


def structural_features(adjacency: Tensor, active: Tensor) -> Tensor:
    outgoing = adjacency.sum(-1)
    incoming = adjacency.sum(-2)
    walk = adjacency / outgoing.clamp_min(1)[..., None]
    power = walk
    diagonals = []
    for _ in range(3):
        power = power @ walk
        diagonals.append(power.diagonal(dim1=-2, dim2=-1))
    return torch.stack([outgoing.log1p(), incoming.log1p(), *diagonals], -1) * active[..., None]


class DirectedGraphBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.output = nn.Linear(dim, dim)
        self.edge_bias_out = nn.Linear(dim, heads, bias=False)
        self.edge_bias_in = nn.Linear(dim, heads, bias=False)
        self.out_message = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.in_message = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.edge_update = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.edge_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes: Tensor, edges: Tensor, adjacency: Tensor, active: Tensor):
        b, n, d = nodes.shape
        normalized = self.norm1(nodes)
        source = normalized[:, :, None].expand(-1, -1, n, -1)
        target = normalized[:, None].expand(-1, n, -1, -1)
        context = torch.cat([source, edges, target], -1)
        outgoing = (self.out_message(context) * adjacency[..., None]).sum(2)
        incoming = (self.in_message(context) * adjacency[..., None]).sum(1)
        nodes = nodes + self.dropout(outgoing / adjacency.sum(2).clamp_min(1).sqrt()[..., None] + incoming / adjacency.sum(1).clamp_min(1).sqrt()[..., None])
        x = self.norm2(nodes)
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        bias = self.edge_bias_out(edges) + self.edge_bias_in(edges.transpose(1, 2))
        scores = scores + bias.permute(0, 3, 1, 2)
        scores = scores.masked_fill(~active[:, None, None, :].bool(), -1e4)
        attention = scores.softmax(-1)
        output = (attention @ v).transpose(1, 2).reshape(b, n, d)
        nodes = (nodes + self.dropout(self.output(output))) * active[..., None]
        nodes = (nodes + self.dropout(self.ffn(self.norm3(nodes)))) * active[..., None]
        source = nodes[:, :, None].expand(-1, -1, n, -1)
        target = nodes[:, None].expand(-1, n, -1, -1)
        edges = self.edge_norm(edges + self.edge_update(torch.cat([source, edges, target], -1))) * adjacency[..., None]
        return nodes, edges


class DirectedGraphEncoder(nn.Module):
    def __init__(self, config: ModelConfig, vocabulary: Vocabulary):
        super().__init__()
        d = config.dim
        self.object_embedding = nn.Parameter(torch.randn(len(vocabulary.objects), d) / math.sqrt(d))
        self.attribute_embedding = nn.Parameter(torch.randn(len(vocabulary.attributes), d) / math.sqrt(d))
        self.relation_embedding = nn.Parameter(torch.randn(len(vocabulary.predicates), d) / math.sqrt(d))
        self.structure_projection = nn.Linear(5, d)
        self.graph_token = nn.Parameter(torch.randn(1, 1, d) / math.sqrt(d))
        self.blocks = nn.ModuleList([DirectedGraphBlock(d, config.heads, config.dropout) for _ in range(config.graph_layers)])
        self.subject_binding = nn.Linear(d, d, bias=False)
        self.object_binding = nn.Linear(d, d, bias=False)
        self.edge_binding = nn.Linear(d, d, bias=False)
        self.readout = nn.Sequential(nn.Linear(3 * d + 2, 2 * d), nn.GELU(), nn.LayerNorm(2 * d), nn.Linear(2 * d, config.output_dim))

    def forward(self, graph: GraphBatch) -> Tensor:
        active = graph.active
        nodes = graph.objects @ self.object_embedding
        nodes = nodes + graph.attributes @ self.attribute_embedding / graph.attributes.sum(-1).clamp_min(1).sqrt()[..., None]
        edges = graph.relations @ self.relation_embedding
        edges = edges / graph.relations.sum(-1).clamp_min(1).sqrt()[..., None]
        adjacency = 1 - (1 - graph.relations).prod(-1)
        nodes = (nodes + self.structure_projection(structural_features(adjacency, active))) * active[..., None]
        b, n, d = nodes.shape
        nodes = torch.cat([self.graph_token.expand(b, -1, -1), nodes], 1)
        padded_edges = edges.new_zeros(b, n + 1, n + 1, d)
        padded_edges[:, 1:, 1:] = edges
        padded_adj = F.pad(adjacency, (1, 0, 1, 0))
        padded_active = F.pad(active, (1, 0), value=1)
        for block in self.blocks:
            nodes, padded_edges = block(nodes, padded_edges, padded_adj, padded_active)
        local_nodes = nodes[:, 1:]
        node_pool = (local_nodes * active[..., None]).sum(1) / active.sum(1).clamp_min(1).sqrt()[..., None]
        subject = self.subject_binding(local_nodes)[:, :, None]
        object_role = self.object_binding(local_nodes)[:, None]
        relation = self.edge_binding(padded_edges[:, 1:, 1:])
        bound = subject * relation * object_role
        edge_pool = (bound * adjacency[..., None]).sum((1, 2)) / adjacency.sum((1, 2)).clamp_min(1).sqrt()[..., None]
        counts = torch.stack([active.sum(1).log1p(), graph.relations.sum((1, 2, 3)).log1p()], -1)
        output = self.readout(torch.cat([nodes[:, 0], node_pool, edge_pool, counts], -1))
        return F.normalize(output.float(), dim=-1)

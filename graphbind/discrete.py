from dataclasses import dataclass
import torch
from torch import Tensor
import torch.nn.functional as F
from .schema import Edge, Node, SceneGraph, Vocabulary


class HardForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, surrogate: Tensor, discrete: Tensor):
        return discrete.clone()

    @staticmethod
    def backward(ctx, gradient: Tensor):
        return gradient, None


def categorical(logits: Tensor, temperature: float, training: bool, stochastic: bool) -> Tensor:
    values = logits.float()
    if training and stochastic:
        uniform = torch.rand_like(values).clamp(1e-6, 1 - 1e-6)
        values = values - torch.log(-torch.log(uniform))
    probabilities = (values / temperature).softmax(-1)
    hard = F.one_hot(values.argmax(-1), values.shape[-1]).to(values.dtype)
    return HardForward.apply(probabilities, hard) if training else hard


def binary(logits: Tensor, temperature: float, training: bool, stochastic: bool) -> Tensor:
    values = logits.float()
    if training and stochastic:
        uniform = torch.rand_like(values).clamp(1e-6, 1 - 1e-6)
        values = values + torch.logit(uniform)
    probabilities = (values / temperature).sigmoid()
    hard = (values > 0).to(values.dtype)
    return HardForward.apply(probabilities, hard) if training else hard


@dataclass
class GraphBatch:
    objects: Tensor
    attributes: Tensor
    relations: Tensor

    @property
    def active(self) -> Tensor:
        return 1 - self.objects[..., 0]

    def to(self, device) -> "GraphBatch":
        return GraphBatch(self.objects.to(device), self.attributes.to(device), self.relations.to(device))

    def detach(self) -> "GraphBatch":
        return GraphBatch(self.objects.detach(), self.attributes.detach(), self.relations.detach())

    def permute(self, order: Tensor) -> "GraphBatch":
        if order.ndim != 1 or sorted(order.tolist()) != list(range(self.objects.shape[1])):
            raise ValueError("order must be a permutation of all slots")
        return GraphBatch(self.objects[:, order], self.attributes[:, order], self.relations[:, order][:, :, order])

    def validate_discrete(self):
        for value in [self.objects, self.attributes, self.relations]:
            if not bool(torch.all((value == 0) | (value == 1))):
                raise ValueError("The bottleneck contains non-discrete values")
        if not bool(torch.all(self.objects.sum(-1) == 1)):
            raise ValueError("Object symbols must be one-hot")
        mask = self.active
        if bool((self.attributes * (1 - mask[..., None])).any()):
            raise ValueError("Attributes on padded nodes")
        legal = mask[:, :, None] * mask[:, None, :]
        legal = legal * (1 - torch.eye(mask.shape[1], device=mask.device))[None]
        if bool((self.relations * (1 - legal[..., None])).any()):
            raise ValueError("Edges touch padded nodes or self loops")

    def to_graphs(self, vocabulary: Vocabulary) -> list[SceneGraph]:
        self.validate_discrete()
        result = []
        object_ids = self.objects.detach().cpu().argmax(-1)
        attrs = self.attributes.detach().cpu()
        relations = self.relations.detach().cpu()
        for batch_index in range(len(object_ids)):
            ids = [i for i, c in enumerate(object_ids[batch_index].tolist()) if c != 0]
            mapping = {old: f"n{new}" for new, old in enumerate(ids)}
            nodes = [Node(
                id=mapping[i], label=vocabulary.objects[object_ids[batch_index, i]],
                attributes=[vocabulary.attributes[a] for a in attrs[batch_index, i].nonzero().flatten().tolist()],
            ) for i in ids]
            edges = [Edge(source=mapping[i], target=mapping[j], predicate=vocabulary.predicates[r])
                     for i, j, r in relations[batch_index].nonzero().tolist()]
            result.append(SceneGraph(nodes=nodes, edges=edges))
        return result

    @classmethod
    def from_graphs(cls, graphs: list[SceneGraph], vocabulary: Vocabulary, max_nodes: int, device="cpu"):
        objects = torch.zeros(len(graphs), max_nodes, len(vocabulary.objects), device=device)
        objects[:, :, 0] = 1
        attributes = torch.zeros(len(graphs), max_nodes, len(vocabulary.attributes), device=device)
        relations = torch.zeros(len(graphs), max_nodes, max_nodes, len(vocabulary.predicates), device=device)
        for b, graph in enumerate(graphs):
            if len(graph.nodes) > max_nodes:
                raise ValueError("Graph exceeds max_nodes; refusing silent truncation")
            indices = {node.id: i for i, node in enumerate(graph.nodes)}
            for i, node in enumerate(graph.nodes):
                objects[b, i, 0] = 0
                objects[b, i, vocabulary.object_id(node.label)] = 1
                for attr in node.attributes:
                    attributes[b, i, vocabulary.attribute_id(attr)] = 1
            for edge in graph.edges:
                if edge.status == "present":
                    relations[b, indices[edge.source], indices[edge.target], vocabulary.predicate_id(edge.predicate)] = 1
        return cls(objects, attributes, relations)


def hard_object_ids(objects: Tensor, presence: Tensor | None = None) -> Tensor:
    if presence is None:
        return objects.argmax(-1)
    if presence.shape != objects.shape[:-1]:
        raise ValueError('Presence and category shapes differ')
    return torch.where(presence > 0, objects[..., 1:].argmax(-1) + 1, 0)


def discretize(prediction, temperature: float, training: bool, stochastic: bool) -> GraphBatch:
    if prediction.structured_order and training and stochastic:
        raise ValueError('Spatial-order graphs require correlated order sampling; independent binary noise would break ordering constraints')
    if prediction.presence is None:
        objects = categorical(prediction.objects, temperature, training, stochastic)
    else:
        presence = binary(prediction.presence, temperature, training, stochastic)
        labels = categorical(prediction.objects[..., 1:], temperature, training, stochastic)
        objects = torch.cat([(1 - presence)[..., None], presence[..., None] * labels], -1)
    active = 1 - objects[..., 0]
    attrs = binary(prediction.attributes, temperature, training, stochastic) * active[..., None]
    relations = binary(prediction.relations, temperature, training, stochastic)
    mask = active[:, :, None] * active[:, None, :]
    mask = mask * (1 - torch.eye(active.shape[1], device=active.device))[None]
    return GraphBatch(objects, attrs, relations * mask[..., None])

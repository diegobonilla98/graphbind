from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .backbones import TokenBatch
from .config import ModelConfig
from .discrete import GraphBatch, discretize
from .graph_encoder import DirectedGraphEncoder
from .losses import graph_supervision, sample_graph_policy
from .order_policy import sample_ordered_policy
from .parser import GraphParser, GraphPrediction
from .schema import Vocabulary


@dataclass
class Reconstruction:
    features: Tensor
    graph: GraphBatch
    prediction: GraphPrediction


class ImageGraphAutoencoder(nn.Module):
    def __init__(self, config: ModelConfig, vocabulary: Vocabulary, feature_dim: int):
        super().__init__()
        if config.mode != "strict" or feature_dim < 1:
            raise ValueError("The image graph autoencoder requires strict mode and positive feature_dim")
        self.config, self.vocabulary, self.feature_dim = config, vocabulary, feature_dim
        self.parser = GraphParser(feature_dim, config, vocabulary)
        self.graph_encoder = DirectedGraphEncoder(config, vocabulary)
        self.reconstructor = nn.Linear(config.output_dim, feature_dim)
        self.reference_parser = deepcopy(self.parser).requires_grad_(False).eval()

    @property
    def device(self):
        return next(self.parameters()).device

    def train(self, mode=True):
        super().train(mode)
        self.reference_parser.eval()
        return self

    def anchor_parser(self):
        self.reference_parser.load_state_dict(self.parser.state_dict())

    def predict(self, tokens: Tensor, padding: Tensor) -> GraphPrediction:
        if tokens.ndim != 3 or tokens.shape[-1] != self.feature_dim:
            raise ValueError("Parser features must have shape [batch, tokens, feature_dim]")
        if padding.shape != tokens.shape[:2] or padding.all(-1).any() or not torch.isfinite(tokens).all():
            raise ValueError("Invalid token padding or nonfinite input features")
        batch = TokenBatch(tokens.detach(), padding, tokens[:, 0].detach())
        return self.parser(batch, image=True)

    def decode_graph(self, graph: GraphBatch) -> Tensor:
        return self.reconstructor(self.graph_encoder(graph)).float()

    def forward(self, tokens: Tensor, padding: Tensor, temperature: float = 1.0) -> Reconstruction:
        prediction = self.predict(tokens, padding)
        graph = discretize(prediction, temperature, self.training, self.config.stochastic_bottleneck)
        return Reconstruction(self.decode_graph(graph), graph, prediction)


def parser_kl(prediction: GraphPrediction, reference: GraphPrediction, omit_structured_order: bool = False) -> Tensor:
    if prediction.structured_order != reference.structured_order:
        raise ValueError('Current and reference parser policy structures differ')
    if prediction.structured_order and not omit_structured_order:
        raise ValueError('Spatial-order KL needs a sampled correlated-order term; request the analytic non-order component explicitly')
    if prediction.structured_order and (prediction.order_axes is None or reference.order_axes is None
            or not torch.equal(prediction.order_axes, reference.order_axes)):
        raise ValueError('Spatial-order KL requires matching predicate-axis metadata')
    object_logp = prediction.objects.float().log_softmax(-1)
    object_p = object_logp.exp()
    object_kl = (object_p * (object_logp - reference.objects.float().log_softmax(-1))).sum((-1, -2)).mean()
    active = 1 - object_p[..., 0]
    valid = active[:, :, None] * active[:, None, :]
    valid = valid * (1 - torch.eye(active.shape[1], device=active.device))[None]
    terms = [object_kl]
    for index, (logits, ref, mask) in enumerate([(prediction.attributes, reference.attributes, active),
                              (prediction.relations, reference.relations, valid)]):
        logits, ref = logits.float(), ref.float()
        p = logits.sigmoid()
        kl = p * (F.logsigmoid(logits) - F.logsigmoid(ref))
        kl = kl + (1 - p) * (F.logsigmoid(-logits) - F.logsigmoid(-ref))
        if index == 1 and prediction.structured_order:
            kl = kl * (prediction.order_axes < 0)
        terms.append((kl.sum(-1) * mask).flatten(1).sum(-1).mean())
    return torch.stack(terms).sum()


def autoencoder_objective(model: ImageGraphAutoencoder, batch: dict, phase: str, variance: Tensor,
                          estimator="reinforce", samples=4, graph_weight=1.0, kl_weight=0.01,
                          temperature=1.0) -> tuple[Tensor, dict]:
    if phase not in {"decoder", "parser", "joint"}:
        raise ValueError("Unknown autoencoder training phase")
    if phase == 'joint' and model.config.parser_kind == 'spatial_order' and estimator != 'reinforce':
        raise ValueError('Spatial-order joint training requires correlated REINFORCE; independent straight-through sampling is unsupported')
    target = batch["target"].to(model.device).detach()
    tokens, padding = batch["tokens"].to(model.device), batch["padding"].to(model.device)
    graphs = [row.graph for row in batch["examples"]]
    zero = model.reconstructor.weight.sum() * 0
    supervision, reconstruction, kl, order_kl = zero, zero, zero, zero
    scale = variance.to(model.device).clamp_min(1e-8)
    if phase == "decoder":
        graph = GraphBatch.from_graphs(graphs, model.vocabulary, model.config.max_nodes, model.device)
        reconstruction = (model.decode_graph(graph) - target).square().mean() / scale
        total = reconstruction
    else:
        prediction = model.predict(tokens, padding)
        if graph_weight > 0:
            supervision, _ = graph_supervision(prediction, graphs, model.vocabulary, True)
        total = graph_weight * supervision
        if phase == "joint":
            hard = discretize(prediction, temperature, model.training, model.config.stochastic_bottleneck)
            with torch.no_grad():
                reference = model.reference_parser(TokenBatch(tokens, padding, tokens[:, 0]), image=True)
            kl = parser_kl(prediction, reference, omit_structured_order=prediction.structured_order)
            if estimator == "reinforce":
                if samples < 2:
                    raise ValueError("Leave-one-out reconstruction requires at least two policy samples")
                costs, probabilities, order_ratios = [], [], []
                for _ in range(samples):
                    if prediction.structured_order:
                        graph, logp, ratio = sample_ordered_policy(prediction, reference)
                        order_ratios.append(ratio)
                    else:
                        graph, logp = sample_graph_policy(prediction)
                    costs.append((model.decode_graph(graph) - target).square().mean(-1) / scale)
                    probabilities.append(logp)
                costs, probabilities = torch.stack(costs), torch.stack(probabilities)
                detached = costs.detach()
                if prediction.structured_order:
                    order_kl = torch.stack(order_ratios).detach().mean()
                    detached = detached + kl_weight * torch.stack(order_ratios).detach()
                baseline = (detached.sum(0, keepdim=True) - detached) / (samples - 1)
                reconstruction = costs.mean()
                policy = ((detached - baseline) * probabilities).mean()
                total = total + reconstruction + policy
                if prediction.structured_order:
                    total = total - policy.detach()
                    kl = kl + order_kl
            elif estimator == "straight_through":
                reconstruction = (model.decode_graph(hard) - target).square().mean() / scale
                total = total + reconstruction
            else:
                raise ValueError("Estimator must be reinforce or straight_through")
            total = total + kl_weight * kl
    return total, {"loss": float(total.detach()), "reconstruction": float(reconstruction.detach()),
                   "graph_supervision": float(supervision.detach()), "reference_kl": float(kl.detach()),
                   "reference_order_kl_mc": float(order_kl.detach())}

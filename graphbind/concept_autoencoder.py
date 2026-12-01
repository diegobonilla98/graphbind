from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .schema import Node, SceneGraph


@dataclass(frozen=True)
class SemanticConcept:
    label: str
    attributes: tuple[str, ...] = ()

    def key(self) -> tuple[str, tuple[str, ...]]:
        return self.label, tuple(sorted(set(self.attributes)))


class DiscreteConceptAutoencoder(nn.Module):
    def __init__(self, concepts: list[SemanticConcept], prototypes: Tensor, budget: int = 8,
                 rank: int = 16, logit_scale: float = 40.):
        super().__init__()
        if len(concepts) != len(prototypes) or prototypes.ndim != 2 or not 0 < budget <= len(concepts):
            raise ValueError('Concept prototype table and explicit semantic budget are incompatible')
        if len({c.key() for c in concepts}) != len(concepts):
            raise ValueError('Each concept must have a unique human-readable label/attribute content')
        self.concepts, self.budget, self.logit_scale = concepts, budget, logit_scale
        self.lookup = {concept.key(): index for index, concept in enumerate(concepts)}
        channels = prototypes.shape[1]
        self.register_buffer('prototypes', F.normalize(prototypes.float(), dim=-1))
        self.encoder_a = nn.Linear(channels, rank, bias=False)
        self.encoder_b = nn.Linear(rank, channels, bias=False)
        nn.init.zeros_(self.encoder_b.weight)
        self.register_buffer('feature_mean', torch.zeros(len(concepts)))
        self.register_buffer('feature_scale', torch.ones(len(concepts)))
        self.decoder = nn.Linear(len(concepts), channels)
        with torch.no_grad():
            self.decoder.weight.copy_(prototypes.T)
            self.decoder.bias.zero_()

    def vocabulary_checksum(self) -> str:
        return hashlib.sha256(json.dumps([concept.key() for concept in self.concepts]).encode()).hexdigest()

    def scores(self, image_embedding: Tensor, reference: bool = False) -> Tensor:
        if image_embedding.ndim != 2 or image_embedding.shape[-1] != self.prototypes.shape[1]:
            raise ValueError('Concept encoder expects frozen image embedding vectors, not pixels or regions')
        values = image_embedding if reference else image_embedding + self.encoder_b(self.encoder_a(image_embedding))
        return self.logit_scale * F.normalize(values.float(), dim=-1) @ self.prototypes.T

    def choose(self, scores: Tensor, sample: bool) -> Tensor:
        values = scores
        if sample:
            uniform = torch.rand_like(scores).clamp(1e-7, 1 - 1e-7)
            values = scores - (-uniform.log()).log()
        return values.topk(self.budget, dim=-1).indices

    def sequence_log_probs(self, scores: Tensor, selected: Tensor) -> Tensor:
        if selected.shape != (len(scores), self.budget):
            raise ValueError('Complete concept-selection trajectory has incompatible shape')
        if any(len(set(row)) != self.budget for row in selected.detach().cpu().tolist()):
            raise ValueError('Plackett-Luce concept selection must not repeat a semantic concept')
        available = torch.ones_like(scores, dtype=torch.bool)
        values = []
        for step in range(self.budget):
            logits = scores.masked_fill(~available, -torch.inf)
            chosen = selected[:, step]
            values.append(logits.gather(1, chosen[:, None])[:, 0] - logits.logsumexp(-1))
            available = available.scatter(1, chosen[:, None], False)
        return torch.stack(values, -1).sum(-1)

    def discrete_features(self, selected: Tensor) -> Tensor:
        features = self.prototypes.new_zeros(len(selected), len(self.concepts))
        return features.scatter_add(1, selected, torch.ones_like(selected, dtype=features.dtype)) / selected.shape[-1]

    def decode_symbols(self, selected: Tensor) -> Tensor:
        return self.decoder((self.discrete_features(selected) - self.feature_mean) / self.feature_scale)

    def graph(self, selected: Tensor) -> SceneGraph:
        if selected.ndim != 1:
            raise ValueError('Serialize one complete discrete concept selection at a time')
        concepts = sorted((self.concepts[index] for index in selected.tolist()), key=lambda c: c.key())
        return SceneGraph(nodes=[Node(id=f'c{i}', label=c.label, attributes=list(c.attributes)) for i, c in enumerate(concepts)])

    def reconstruct_graph(self, graph: SceneGraph) -> Tensor:
        if graph.edges:
            raise ValueError('The explicit concept-set ablation has no relational output; use a graph model for edges')
        keys = [(n.label, tuple(sorted(set(n.attributes)))) for n in graph.nodes]
        if not keys or any(key not in self.lookup for key in keys) or len(set(keys)) != len(keys):
            raise ValueError('Graph is outside this declared concept-presence vocabulary; not a physical-instance inventory')
        indices = torch.tensor([[self.lookup[key] for key in keys]], device=self.prototypes.device)
        return self.decode_symbols(indices)[0]

    @torch.no_grad()
    def fit_decoder(self, features: Tensor, targets: Tensor, ridge: float) -> None:
        if ridge <= 0:
            raise ValueError('Ridge must be positive')
        self.feature_mean.copy_(features.mean(0))
        self.feature_scale.copy_(features.std(0, unbiased=False).clamp_min(.02))
        x = (features - self.feature_mean) / self.feature_scale
        mean = targets.mean(0)
        gram = x @ x.T
        gram.diagonal().add_(ridge * len(features))
        coefficients = torch.linalg.solve(gram, targets - mean)
        self.decoder.weight.copy_((x.T @ coefficients).T)
        self.decoder.bias.copy_(mean)

    def joint_loss(self, image_embedding: Tensor, variance: Tensor, samples: int = 2, kl_weight: float = .02):
        if samples < 2:
            raise ValueError('Joint concept autoencoding needs independent graph samples for its baseline')
        scores, reference = self.scores(image_embedding), self.scores(image_embedding, reference=True).detach()
        costs, probabilities, log_ratios = [], [], []
        for _ in range(samples):
            selected = self.choose(scores, sample=True)
            reconstruction = self.decode_symbols(selected)
            costs.append((reconstruction - image_embedding).square().mean(-1) / variance)
            logp = self.sequence_log_probs(scores, selected)
            probabilities.append(logp)
            log_ratios.append(logp - self.sequence_log_probs(reference, selected))
        costs, probabilities, log_ratios = map(torch.stack, (costs, probabilities, log_ratios))
        regularized = costs.detach() + kl_weight * log_ratios.detach()
        baseline = (regularized.sum(0) - regularized) / (samples - 1)
        policy = ((regularized - baseline) * probabilities).mean()
        loss = costs.mean() + kl_weight * log_ratios.detach().mean() + policy - policy.detach()
        return loss, {'normalized_mse': float(costs.detach().mean()),
            'reference_kl_nats_per_ordered_selection': float(log_ratios.detach().mean()),
            'independent_samples': samples}


def load_concept_autoencoder(path: str | Path, device: str = 'cpu') -> tuple[DiscreteConceptAutoencoder, dict]:
    payload = torch.load(path, weights_only=True, map_location='cpu')
    if payload.get('format') != 'discrete_semantic_concept_autoencoder_v1':
        raise ValueError('Unsupported concept autoencoder checkpoint format')
    concepts = [SemanticConcept(c['label'], tuple(c['attributes'])) for c in payload['concepts']]
    settings = payload['settings']
    model = DiscreteConceptAutoencoder(concepts, payload['model']['prototypes'], settings['semantic_budget'],
        settings['rank'], settings['logit_scale']).to(device)
    if payload['vocabulary_checksum'] != model.vocabulary_checksum():
        raise ValueError('Concept checkpoint vocabulary checksum differs')
    contract = payload['target_contract']
    if contract['kind'] != 'pooled' or contract['normalization'] != 'l2' or contract['channels'] != model.prototypes.shape[1] or not contract.get('revision'):
        raise ValueError('Concept checkpoint fixed-image target contract is incompatible')
    model.load_state_dict(payload['model'], strict=True)
    return model, payload

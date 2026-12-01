import torch
from torch import Tensor
import torch.nn.functional as F
from .discrete import GraphBatch
from .parser import GraphPrediction

ORDER_POLICY_VERSION = 'plackett_luce_v1'


def plackett_luce_log_prob(scores: Tensor, order: Tensor) -> Tensor:
    if scores.ndim != 1 or order.shape != scores.shape or order.dtype != torch.long:
        raise ValueError('Plackett-Luce scores and a full integer permutation must be vectors of equal length')
    if not torch.isfinite(scores).all():
        raise ValueError('Order utilities must be finite')
    if not torch.equal(order.sort().values, torch.arange(len(scores), device=order.device)):
        raise ValueError('Order must contain each eligible node exactly once')
    if not len(scores):
        return scores.sum() * 0
    ranked = scores.float()[order]
    denominators = ranked.flip(0).logcumsumexp(0).flip(0)
    return (ranked - denominators).sum()


def sample_ordered_policy(prediction: GraphPrediction, reference: GraphPrediction | None = None) -> tuple[GraphBatch, Tensor, Tensor]:
    if not prediction.structured_order or prediction.order_scores is None or prediction.order_axes is None or prediction.order_signs is None:
        raise ValueError('Correlated order sampling requires order utilities and predicate metadata')
    batch, slots, _ = prediction.objects.shape
    axes, signs = prediction.order_axes, prediction.order_signs
    if prediction.order_scores.shape != (batch, slots, 2) or axes.shape != prediction.relations.shape[-1:] or signs.shape != axes.shape:
        raise ValueError('Order policy shapes do not match the node and predicate inventory')
    if reference is not None:
        if not reference.structured_order or reference.order_scores is None or reference.order_axes is None or reference.order_signs is None:
            raise ValueError('Order reference must provide the same structured policy metadata')
        if reference.order_scores.shape != prediction.order_scores.shape or not torch.equal(axes, reference.order_axes) or not torch.equal(signs, reference.order_signs):
            raise ValueError('Current and reference spatial-order policies are incompatible')
    object_distribution = torch.distributions.Categorical(logits=prediction.objects.float())
    ids = object_distribution.sample()
    active = (ids != 0).float()
    objects = F.one_hot(ids, prediction.objects.shape[-1]).float()
    attr_distribution = torch.distributions.Bernoulli(logits=prediction.attributes.float())
    raw_attrs = attr_distribution.sample()
    edge_distribution = torch.distributions.Bernoulli(logits=prediction.relations.float())
    raw_edges = edge_distribution.sample()
    ordinary = axes < 0
    valid = active[:, :, None] * active[:, None, :]
    valid = valid * (1 - torch.eye(slots, device=active.device))[None]
    logp = object_distribution.log_prob(ids).sum(-1)
    logp = logp + (attr_distribution.log_prob(raw_attrs) * active[..., None]).sum((1, 2))
    order_ratios, order_logps = [], []
    rank_axes = sorted(set(axes[axes >= 0].tolist()))
    for b in range(batch):
        eligible = active[b].nonzero().flatten()
        ratio = prediction.order_scores[b].sum() * 0
        joint_order_logp = ratio
        for axis in rank_axes:
            scores = prediction.order_scores[b, eligible, axis].float()
            uniforms = torch.rand_like(scores).clamp(1e-6, 1 - 1e-6)
            order = (scores.detach() - (-uniforms.log()).log()).argsort(descending=True, stable=True)
            probability = plackett_luce_log_prob(scores, order)
            joint_order_logp = joint_order_logp + probability
            if reference is not None:
                ref_scores = reference.order_scores[b, eligible, axis].detach().float()
                ratio = ratio + probability - plackett_luce_log_prob(ref_scores, order)
            ranks = torch.zeros(slots, device=active.device, dtype=torch.long)
            ranks[eligible[order]] = torch.arange(len(eligible), device=active.device)
            for predicate in (axes == axis).nonzero().flatten().tolist():
                order_edges = ranks[:, None] < ranks[None] if signs[predicate] > 0 else ranks[:, None] > ranks[None]
                raw_edges[b, :, :, predicate] = order_edges.to(raw_edges.dtype)
        order_ratios.append(ratio)
        order_logps.append(joint_order_logp)
    graph = GraphBatch(objects, raw_attrs * active[..., None], raw_edges * valid[..., None])
    logp = logp + (edge_distribution.log_prob(raw_edges) * valid[..., None] * ordinary).sum((1, 2, 3))
    return graph, logp + torch.stack(order_logps), torch.stack(order_ratios)

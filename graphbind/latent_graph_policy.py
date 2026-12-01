from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING
import torch
from torch import Tensor, nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from .latent_graph_lm import LatentGraphLM, VisualLatents


@dataclass
class GraphPolicyTrace:
    latents: VisualLatents
    tokens: Tensor
    schema: dict | None
    temperature: float
    sampled: bool


class PolicyLowRank(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=5 ** .5)
        self.scale = 1.

    def forward(self, value: Tensor) -> Tensor:
        original = self.base(value)
        update = F.linear(F.linear(value.float(), self.lora_a), self.lora_b).to(original.dtype)
        return original + update * self.scale


def attach_policy_adapters(module: nn.Module, rank: int = 8) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in {'q_proj', 'v_proj'}:
            setattr(module, name, PolicyLowRank(child, rank))
            count += 1
        else:
            count += attach_policy_adapters(child, rank)
    return count


@contextmanager
def adapters_enabled(module: nn.Module, enabled: bool):
    adapters = [(m, m.scale) for m in module.modules() if isinstance(m, PolicyLowRank)]
    for adapter, scale in adapters:
        adapter.scale = scale if enabled else 0.
    try:
        yield
    finally:
        for adapter, scale in adapters:
            adapter.scale = scale


def conditional_token_log_probs(controller: LatentGraphLM, trace: GraphPolicyTrace, reference: bool = False) -> Tensor:
    if not trace.sampled:
        raise ValueError('Reconstruction policy gradients require independently sampled, not greedy, graph traces')
    prefix = trace.latents.tensors
    count, first = len(trace.tokens), prefix['input_ids'].shape[-1]
    suffix = trace.tokens.to(controller.device).clone()[None]
    inputs = {key: value.to(controller.device).clone() for key, value in prefix.items()}
    inputs['input_ids'] = torch.cat([inputs['input_ids'], suffix], -1)
    inputs['attention_mask'] = torch.cat([inputs['attention_mask'], torch.ones_like(suffix)], -1)
    if 'mm_token_type_ids' in inputs:
        inputs['mm_token_type_ids'] = torch.cat([inputs['mm_token_type_ids'], torch.zeros_like(suffix)], -1)
    allowed_function = controller.grammar.prefix_function(trace.schema) if trace.schema is not None else None
    allowed, stochastic = {}, []
    fixed = []
    for index, token in enumerate(trace.tokens.tolist()):
        values = allowed_function(0, inputs['input_ids'][0, :first + index]) if allowed_function else None
        if values is not None and token not in values:
            raise ValueError('Recorded action is outside its exact JSON grammar; refuse incorrect policy likelihood')
        if values is not None and len(values) == 1:
            fixed.append(index)
        else:
            stochastic.append(index)
            allowed[index] = values
    with torch.set_grad_enabled(not reference), adapters_enabled(controller.model, not reference), controller.cached_vision(trace.latents):
        hidden = controller.model.model(**inputs, pixel_values=torch.zeros(1, device=controller.device), use_cache=False).last_hidden_state
        hidden = hidden[0, first - 1:first + count - 1]
        result = [hidden[i].sum() * 0 for i in range(count)]
        for offset in range(0, len(stochastic), 16):
            positions = stochastic[offset:offset + 16]
            logits = controller.model.lm_head(hidden[positions]).float() / trace.temperature
            for row, index in enumerate(positions):
                choices = allowed[index]
                if choices is None:
                    selected = logits[row]
                    actual = int(trace.tokens[index])
                else:
                    selected = logits[row, torch.tensor(choices, device=controller.device)]
                    actual = choices.index(int(trace.tokens[index]))
                result[index] = selected[actual] - selected.logsumexp(0)
        return torch.stack(result)


def reconstruction_policy_objective(costs: Tensor, current: list[Tensor], reference: list[Tensor], kl_weight: float):
    if len(costs) < 2 or len(current) != len(costs) or len(reference) != len(costs):
        raise ValueError('Independent-sample leave-one-out reconstruction policy requires at least two complete rollouts')
    log_probabilities = torch.stack([values.sum() for values in current])
    reference_probabilities = torch.stack([values.detach().sum() for values in reference])
    log_ratios = log_probabilities - reference_probabilities
    regularized_costs = costs.detach() + kl_weight * log_ratios.detach()
    baseline = (regularized_costs.sum() - regularized_costs) / (len(costs) - 1)
    score_loss = ((regularized_costs - baseline) * log_probabilities).mean()
    kl = log_ratios.detach().mean()
    loss = costs.mean() + kl_weight * kl + score_loss - score_loss.detach()
    return loss, {'normalized_reconstruction_mse': float(costs.detach().mean()),
        'reference_kl_nats_per_graph': float(kl.detach()), 'independent_samples': len(costs),
        'kl_units': 'Sampled sequence KL log ratio summed over complete grammar-normalized decisions; finite samples may be negative. Included in score-function reward with an independent baseline.'}

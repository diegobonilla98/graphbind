import re
from collections.abc import Callable
import torch
from torch import Tensor


def label_predicate_mask(text: str, offsets: list[tuple[int, int]]) -> Tensor:
    spans = [match.span(2) for match in re.finditer(r'"(label|predicate)":("(?:\\.|[^"\\])*")', text)]
    return torch.tensor([any(start < right and end > left for left, right in spans)
        for start, end in offsets], dtype=torch.bool)


def loss_partition(log_probabilities: Tensor, semantic: Tensor) -> dict:
    if log_probabilities.ndim != 1 or semantic.shape != log_probabilities.shape:
        raise ValueError('Token likelihood partitions require aligned one-dimensional masks')
    values = -log_probabilities.detach().float().cpu()
    semantic = semantic.cpu()
    return {'all_token_ce': float(values.mean()),
        'label_predicate_ce': float(values[semantic].mean()) if semantic.any() else None,
        'other_token_ce': float(values[~semantic].mean()) if (~semantic).any() else None,
        'tokens': len(values), 'label_predicate_tokens': int(semantic.sum()),
        'scope': 'Teacher-forced token likelihood, partitioned by object labels/predicates versus all other tokens. This is not graph accuracy.'}


def decode_consistency_metrics(expected: Tensor, cached: Tensor) -> dict:
    if expected.ndim != 2 or expected.shape != cached.shape:
        raise ValueError('Decode comparison requires matched token-by-vocabulary logits')
    reference = expected.float().log_softmax(-1)
    actual = cached.float().log_softmax(-1)
    divergence = (reference.exp()*(reference-actual)).sum(-1)
    agreement = expected.argmax(-1)==cached.argmax(-1)
    return {'tokens': expected.shape[0], 'top1_agreement': float(agreement.float().mean()),
        'mean_distribution_kl_nats': float(divergence.mean()), 'max_distribution_kl_nats': float(divergence.max()),
        'max_abs_raw_logit_difference': float((expected-cached).abs().max())}


def prime_json_prefix(allowed: Callable, prompt: Tensor, prefix: Tensor) -> Callable:
    sequence = prompt.tolist()
    for token in prefix.tolist():
        if token not in allowed(0, torch.tensor(sequence)):
            raise ValueError('Supplied diagnostic prefix violates the exact grammar; no repair or truncation')
        sequence.append(token)
    return allowed


def inventory_prefix_tokens(tokenizer, inventory_wire: str) -> tuple[Tensor, str]:
    boundary = inventory_wire.rindex(',"edges":')+len(',"edges')
    encoded = tokenizer(inventory_wire, add_special_tokens=False, return_offsets_mapping=True)
    count = sum(end <= boundary for start, end in encoded['offset_mapping'])
    ids = torch.tensor(encoded['input_ids'][:count], dtype=torch.long)
    prefix = tokenizer.decode(ids.tolist())
    if not prefix or ',"edges":[' in prefix:
        raise ValueError('Inventory diagnostic must end before the edge-array token, without supplying edge values')
    return ids, prefix

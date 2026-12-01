from contextlib import contextmanager
from collections.abc import Iterator
import torch
from torch import Tensor, nn
import torch.nn.functional as F


class AdapterBankLinear(nn.Module):
    def __init__(self, base: nn.Linear, names: tuple[str, ...], rank: int):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.ParameterDict({name: nn.Parameter(torch.empty(rank, base.in_features,
            device=base.weight.device, dtype=torch.float32)) for name in names})
        self.b = nn.ParameterDict({name: nn.Parameter(torch.zeros(base.out_features, rank,
            device=base.weight.device, dtype=torch.float32)) for name in names})
        for parameter in self.a.values():
            nn.init.kaiming_uniform_(parameter, a=5 ** .5)
        self.active: str | None = None

    def forward(self, value: Tensor) -> Tensor:
        result = self.base(value)
        if self.active is None:
            return result
        update = F.linear(F.linear(value.float(), self.a[self.active]), self.b[self.active])
        return result + update.to(result.dtype)


def attach_adapter_banks(module: nn.Module, names: tuple[str, ...], rank: int = 8) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in {'q_proj', 'v_proj'}:
            setattr(module, name, AdapterBankLinear(child, names, rank))
            count += 1
        else:
            count += attach_adapter_banks(child, names, rank)
    return count


@contextmanager
def active_adapter(module: nn.Module, name: str | None) -> Iterator[None]:
    adapters = [(child, child.active) for child in module.modules() if isinstance(child, AdapterBankLinear)]
    if not adapters:
        raise ValueError('Pretrained language stack has no adapter banks')
    for child, _ in adapters:
        if name is not None and name not in child.a:
            raise ValueError(f'Unknown pretrained adapter bank: {name}')
        child.active = name
    try:
        yield
    finally:
        for child, previous in adapters:
            child.active = previous


def bank_parameters(module: nn.Module, name: str) -> list[nn.Parameter]:
    return [parameter for child in module.modules() if isinstance(child, AdapterBankLinear)
            for parameter in (child.a[name], child.b[name])]


@torch.no_grad()
def copy_adapter(module: nn.Module, source: str, target: str) -> None:
    for child in module.modules():
        if isinstance(child, AdapterBankLinear):
            child.a[target].copy_(child.a[source])
            child.b[target].copy_(child.b[source])

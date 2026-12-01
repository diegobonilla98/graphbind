import math
import torch
from torch import Tensor


def reference_boxes(count: int) -> Tensor:
    if count < 1:
        raise ValueError('Reference inventory must be positive')
    sizes = [(.03, .03), (.06, .06), (.12, .12), (.24, .24), (.48, .48), (.85, .85), (.5, .15), (.15, .5)]
    def radical_inverse(index, base):
        value, scale = 0., 1.
        while index:
            index, digit = divmod(index, base)
            scale /= base
            value += digit * scale
        return value
    values = []
    for i in range(count):
        point = i + 1
        x, y = radical_inverse(point, 2), radical_inverse(point, 3)
        w, h = sizes[i % len(sizes)]
        values.append([x, y, w, h])
    return torch.tensor(values)


def spatial_positions(side: int, dim: int, device) -> Tensor:
    if dim % 4:
        raise ValueError('Spatial position width must be divisible by four')
    y, x = torch.meshgrid((torch.arange(side, device=device) + .5) / side,
        (torch.arange(side, device=device) + .5) / side, indexing='ij')
    frequency = 2 * math.pi * torch.exp(-math.log(10000) * torch.arange(dim // 4, device=device) / max(1, dim // 4 - 1))
    return torch.cat([(x[..., None] * frequency).sin(), (x[..., None] * frequency).cos(),
        (y[..., None] * frequency).sin(), (y[..., None] * frequency).cos()], -1).reshape(side * side, dim)


def reference_pool_weights(references: Tensor, side: int) -> Tensor:
    weights = torch.zeros(len(references), side * side)
    for i, (cx, cy, width, height) in enumerate(references.detach().cpu().tolist()):
        for dx in [-.4, 0., .4]:
            for dy in [-.4, 0., .4]:
                x = min(side - 1., max(0., (cx + dx * width) * side - .5))
                y = min(side - 1., max(0., (cy + dy * height) * side - .5))
                x0, y0 = math.floor(x), math.floor(y)
                x1, y1 = min(side - 1, x0 + 1), min(side - 1, y0 + 1)
                wx, wy = x - x0, y - y0
                for index, value in [(y0 * side + x0, (1 - wx) * (1 - wy)), (y0 * side + x1, wx * (1 - wy)),
                        (y1 * side + x0, (1 - wx) * wy), (y1 * side + x1, wx * wy)]:
                    weights[i, index] += value / 9
    return weights


def reference_pool(tokens: Tensor, references: Tensor, weights: Tensor | None = None) -> Tensor:
    side = math.isqrt(tokens.shape[1])
    if side * side != tokens.shape[1] or side < 2:
        raise ValueError('Spatial anchors require a complete square patch grid, not a pooled embedding')
    if weights is None:
        weights = reference_pool_weights(references, side).to(tokens.device)
    if weights.shape != (len(references), tokens.shape[1]):
        raise ValueError('Reference pooling weights do not match the full patch grid')
    return weights.to(tokens.dtype) @ tokens


def refine_reference_boxes(references: Tensor, offsets: Tensor) -> Tensor:
    raw = torch.logit(references.clamp(1e-4, 1 - 1e-4)) + offsets.float()
    center, size = raw.sigmoid().split(2, -1)
    return torch.cat([(center - size / 2).clamp(0, 1), (center + size / 2).clamp(0, 1)], -1)

from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .backbones import TokenBatch
from .config import ModelConfig
from .schema import Vocabulary
from .spatial_queries import reference_boxes, reference_pool, reference_pool_weights, refine_reference_boxes, spatial_positions


@dataclass
class GraphPrediction:
    objects: Tensor
    attributes: Tensor
    relations: Tensor
    boxes: Tensor
    presence: Tensor | None = None
    structured_order: bool = False
    order_scores: Tensor | None = None
    order_axes: Tensor | None = None
    order_signs: Tensor | None = None


def pair_geometry(boxes: Tensor) -> Tensor:
    centers = (boxes[..., :2] + boxes[..., 2:]) / 2
    sizes = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1e-4)
    delta = centers[:, None] - centers[:, :, None]
    ratio = (sizes[:, :, None] / sizes[:, None]).log()
    return torch.cat([delta, ratio], dim=-1)


class GraphParser(nn.Module):
    def __init__(self, input_dim: int, config: ModelConfig, vocabulary: Vocabulary):
        super().__init__()
        d = config.dim
        self.kind = config.parser_kind
        self.input_projection = nn.Linear(input_dim, d)
        self.queries = nn.Parameter(torch.randn(config.max_nodes, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, config.heads, d * 4, config.dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, config.parser_layers, norm=nn.LayerNorm(d))
        self.object_head = nn.Linear(d, len(vocabulary.objects))
        self.attribute_head = nn.Linear(d, len(vocabulary.attributes))
        self.box_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))
        self.subject = nn.Linear(d, d)
        self.object_role = nn.Linear(d, d)
        self.relation_head = nn.Sequential(nn.Linear(4 * d + 4, 2 * d), nn.GELU(), nn.LayerNorm(2 * d), nn.Linear(2 * d, len(vocabulary.predicates)))
        nn.init.constant_(self.attribute_head.bias, -2.0)
        nn.init.constant_(self.relation_head[-1].bias, -2.0)
        if self.kind != 'slots':
            self.register_buffer('references', reference_boxes(config.max_nodes))
            self.register_buffer('pooling_weights', torch.empty(0), persistent=False)
            self.reference_projection = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
            self.context_gate = nn.Parameter(torch.tensor(.1))
            self.queries.requires_grad_(False)
            nn.init.zeros_(self.box_head[-1].weight)
            nn.init.zeros_(self.box_head[-1].bias)
        if self.kind in {'spatial_presence', 'spatial_order'}:
            self.presence_head = nn.Linear(d, 1)
        self.structured_predicate_ids = ()
        if self.kind == 'spatial_order':
            self.order_head = nn.Linear(d, 2)
            nn.init.zeros_(self.order_head.weight)
            nn.init.zeros_(self.order_head.bias)
            self.order_scale = config.spatial_order_scale
            rules = {'left of': (0, 1.), 'to the left of': (0, 1.),
                'right of': (0, -1.), 'to the right of': (0, -1.), 'above': (1, 1.), 'below': (1, -1.)}
            axes = [rules[p][0] if p in rules else -1 for p in vocabulary.predicates]
            signs = [rules[p][1] if p in rules else 0. for p in vocabulary.predicates]
            self.register_buffer('order_axes', torch.tensor(axes), persistent=False)
            self.register_buffer('order_signs', torch.tensor(signs), persistent=False)
            self.structured_predicate_ids = tuple(i for i, axis in enumerate(axes) if axis >= 0)

    def encode_states(self, batch: TokenBatch) -> tuple[Tensor, Tensor]:
        if self.kind != 'slots':
            return self.encode_spatial(batch)
        tokens = self.input_projection(batch.tokens)
        queries = self.queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        h = self.decoder(queries, tokens, memory_key_padding_mask=batch.padding)
        raw = self.box_head(h).sigmoid()
        lower = torch.minimum(raw[..., :2], raw[..., 2:])
        upper = torch.maximum(raw[..., :2], raw[..., 2:])
        boxes = torch.cat([lower, upper], -1)
        return h, boxes

    def classify(self, h: Tensor) -> tuple[Tensor, Tensor | None]:
        raw = self.object_head(h)
        if self.kind not in {'spatial_presence', 'spatial_order'}:
            return raw, None
        presence = self.presence_head(h).squeeze(-1).float()
        objects = torch.cat([F.logsigmoid(-presence)[..., None],
            F.logsigmoid(presence)[..., None] + raw[..., 1:].float().log_softmax(-1)], -1)
        return objects, presence

    def encode_spatial(self, batch: TokenBatch) -> tuple[Tensor, Tensor]:
        if bool(batch.padding.any()):
            raise ValueError('Spatial parser requires an unpadded fixed-resolution patch grid')
        tokens = self.input_projection(F.layer_norm(batch.tokens, (batch.tokens.shape[-1],)))
        side = math.isqrt(tokens.shape[1])
        if self.pooling_weights.shape != (len(self.references), tokens.shape[1]):
            self.pooling_weights = reference_pool_weights(self.references, side).to(tokens.device)
        content = F.layer_norm(reference_pool(tokens, self.references, self.pooling_weights), (tokens.shape[-1],))
        position = self.reference_projection(self.references)
        memory = tokens + spatial_positions(side, tokens.shape[-1], tokens.device).to(tokens.dtype)[None]
        context = self.decoder(content + position[None], memory)
        h = F.layer_norm(content + self.context_gate * context, (tokens.shape[-1],))
        boxes = refine_reference_boxes(self.references[None], self.box_head(h + position[None]))
        return h, boxes

    def relation_rows(self, h: Tensor, boxes: Tensor, start: int, end: int, image: bool,
                      predicate_ids: Tensor | None = None) -> Tensor:
        n = h.shape[1]
        if not 0 <= start < end <= n:
            raise ValueError('Relation row interval must be inside the complete node inventory')
        subject = self.subject(h[:, start:end])[:, :, None].expand(-1, -1, n, -1)
        object_role = self.object_role(h)[:, None].expand(-1, end - start, -1, -1)
        if image:
            centers = (boxes[..., :2] + boxes[..., 2:]) / 2
            sizes = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1e-4)
            delta = centers[:, None] - centers[:, start:end, None]
            ratio = (sizes[:, start:end, None] / sizes[:, None]).log()
            geometry = torch.cat([delta, ratio], -1)
        else:
            geometry = h.new_zeros(h.shape[0], end - start, n, 4)
        features = torch.cat([subject, object_role, subject * object_role, subject - object_role, geometry], -1)
        if predicate_ids is not None:
            for layer in list(self.relation_head.children())[:-1]:
                features = layer(features)
            output = self.relation_head[-1]
            scores = F.linear(features, output.weight[predicate_ids], output.bias[predicate_ids])
        else:
            scores = self.relation_head(features)
        if self.kind == 'spatial_order':
            positions = (torch.logit(self.references[None, :, :2].clamp(1e-4, 1 - 1e-4))
                + self.order_head(h).float()).sigmoid()
            delta = positions[:, None] - positions[:, start:end, None]
            axes = self.order_axes if predicate_ids is None else self.order_axes[predicate_ids]
            signs = self.order_signs if predicate_ids is None else self.order_signs[predicate_ids]
            ordering = self.order_scale * delta[..., axes.clamp_min(0)] * signs
            scores = torch.where(axes >= 0, ordering.to(scores.dtype), scores)
        return scores

    def order_utilities(self, h: Tensor) -> Tensor:
        if self.kind != 'spatial_order':
            raise ValueError('Order utilities require the spatial_order parser')
        positions = (torch.logit(self.references[None, :, :2].clamp(1e-4, 1 - 1e-4))
            + self.order_head(h).float()).sigmoid()
        return -self.order_scale * positions

    def forward(self, batch: TokenBatch, image: bool) -> GraphPrediction:
        if not image and self.kind != 'slots':
            raise ValueError('Spatial anchors are an image-parser ablation, not a text parser')
        h, boxes = self.encode_states(batch)
        objects, presence = self.classify(h)
        structured = self.kind == 'spatial_order'
        return GraphPrediction(objects, self.attribute_head(h), self.relation_rows(h, boxes, 0, h.shape[1], image),
            boxes, presence, structured, self.order_utilities(h) if structured else None,
            self.order_axes if structured else None, self.order_signs if structured else None)

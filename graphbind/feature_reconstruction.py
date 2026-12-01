import math
from pathlib import Path
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .config import ModelConfig
from .discrete import GraphBatch
from .graph_encoder import DirectedGraphEncoder
from .schema import Vocabulary


def reconstruction_target(tokens: Tensor, pooled: Tensor, kind: str = 'pooled', grid_size: int = 4) -> Tensor:
    if tokens.ndim != 2 or pooled.ndim != 1 or tokens.shape[-1] != len(pooled):
        raise ValueError('Feature targets require [patches, channels] tokens and one pooled vector with matching channels')
    if not torch.isfinite(tokens).all() or not torch.isfinite(pooled).all():
        raise ValueError('Reconstruction targets must be finite')
    if kind == 'pooled':
        return F.normalize(pooled.float(), dim=0)
    if kind != 'spatial':
        raise ValueError('Reconstruction target must be pooled or spatial')
    side = math.isqrt(tokens.shape[0])
    if side * side != tokens.shape[0] or not 1 <= grid_size <= side:
        raise ValueError('Spatial targets require a complete square patch grid and a valid output grid size')
    image = tokens.float().T.reshape(1, tokens.shape[-1], side, side)
    cells = F.adaptive_avg_pool2d(image, (grid_size, grid_size))[0].permute(1, 2, 0)
    return F.normalize(cells, dim=-1).flatten()


class GraphFeatureDecoder(nn.Module):
    def __init__(self, config: ModelConfig, vocabulary: Vocabulary, mean: Tensor, scale: Tensor):
        super().__init__()
        if config.mode != 'strict' or mean.ndim != 1 or not len(mean) or not torch.isfinite(mean).all() or scale.numel() != 1 or not torch.isfinite(scale).all() or scale <= 0:
            raise ValueError('Graph feature decoder requires strict mode, a vector mean and positive scalar training scale')
        self.config, self.vocabulary = config, vocabulary
        self.encoder = DirectedGraphEncoder(config, vocabulary)
        self.reconstructor = nn.Linear(config.output_dim, len(mean))
        nn.init.zeros_(self.reconstructor.weight)
        nn.init.zeros_(self.reconstructor.bias)
        self.register_buffer('target_mean', mean.detach().float().clone())
        self.register_buffer('target_scale', scale.detach().float().reshape(()).clone())

    def forward(self, graph: GraphBatch) -> Tensor:
        return self.target_mean + self.target_scale * self.reconstructor(self.encoder(graph)).float()


def load_graph_feature_decoder(path: str | Path, device='cpu') -> tuple[GraphFeatureDecoder, dict]:
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != 'graph_feature_decoder_v2':
        raise ValueError('Expected an explicit v2 target contract; migrate historical probe metadata before standalone decoding')
    vocabulary = Vocabulary(**{k: tuple(tuple(x) if isinstance(x, list) else x for x in v) for k, v in payload['vocabulary'].items()})
    if vocabulary.fingerprint() != payload['vocabulary_checksum']:
        raise ValueError('Graph decoder vocabulary checksum mismatch')
    contract = payload['target_contract']
    if contract.get('kind') not in {'pooled', 'spatial'} or contract.get('normalization') != 'l2_per_feature_vector' or contract.get('graph_input') not in {'full', 'nodes'}:
        raise ValueError('Graph decoder target contract requires a supported kind, normalization and graph input view')
    if any(type(contract.get(key)) is not int or contract[key] < 1 for key in ['grid_size', 'channels']):
        raise ValueError('Graph decoder target contract requires positive integer grid size and channels')
    if contract['kind'] == 'pooled' and contract['grid_size'] != 1:
        raise ValueError('Pooled graph decoder target requires grid size one')
    cells = contract['grid_size'] ** 2
    if payload['model']['target_mean'].numel() != cells * contract['channels']:
        raise ValueError('Graph decoder target contract and output dimension differ')
    if not payload['feature_identity'].get('revision'):
        raise ValueError('Graph decoder checkpoint must record the resolved frozen feature revision')
    model = GraphFeatureDecoder(ModelConfig(**payload['settings']['model']), vocabulary,
        payload['model']['target_mean'], payload['model']['target_scale']).to(device)
    model.load_state_dict(payload['model'], strict=True)
    if payload['settings']['label_initialization'] == 'frozen_siglip_text':
        for name in ['object_embedding', 'attribute_embedding', 'relation_embedding']:
            getattr(model.encoder, name).requires_grad_(False)
    return model, payload

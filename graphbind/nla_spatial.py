"""Read a canonical graph into the original spatial visual feature field."""
import torch
from torch.nn import functional as F

from .nla_graph import compact_graph

GRID = 12
TILES = 3
PATCH = GRID // TILES
PREFIX = 'Describe what visual scene is expressed by this message:\n'
ANCHORS = tuple(f'{row} {col}' for row in ('top', 'middle', 'bottom')
                for col in ('left', 'center', 'right'))


def pack_field(field):
    """Partition a 12x12 field into nine row-major 4x4 fields."""
    n, _, channels = field.shape
    return (field.reshape(n, TILES, PATCH, TILES, PATCH, channels)
            .permute(0, 1, 3, 2, 4, 5).reshape(n, TILES**2, PATCH**2 * channels))


def unpack_field(tiles):
    n, _, width = tiles.shape
    channels = width // PATCH**2
    return (tiles.reshape(n, TILES, TILES, PATCH, PATCH, channels)
            .permute(0, 1, 3, 2, 4, 5).reshape(n, GRID**2, channels))


class QwenSpatialGraphEncoder:
    """Frozen Qwen text states at nine scene-independent, named location queries."""

    def __init__(self, controller):
        self.controller = controller
        self.language = controller.model.model.language_model
        self.tokenizer = controller.processor.tokenizer
        self.pad = controller.model.generation_config.pad_token_id
        self.suffixes = [self.tokenizer.encode(f'\nVisual content at the {anchor} of the image:',
                                                add_special_tokens=False) for anchor in ANCHORS]

    @torch.no_grad()
    def encode(self, messages, batch_size=16):
        device = self.controller.device
        vectors = []
        for start in range(0, len(messages), batch_size):
            sequences, locations = [], []
            for message in messages[start:start+batch_size]:
                ids = self.tokenizer.encode(PREFIX + message + '\nScene:', add_special_tokens=False)
                index = [len(ids)-1]
                for suffix in self.suffixes:
                    ids.extend(suffix)
                    index.append(len(ids)-1)
                sequences.append(torch.tensor(ids))
                locations.append(index)
            ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True,
                                                  padding_value=self.pad).to(device)
            positions = torch.tensor(locations, device=device)
            mask = torch.arange(ids.shape[1], device=device)[None] <= positions[:, -1:]
            hidden = self.language(input_ids=ids, attention_mask=mask.long(),
                                   use_cache=False).last_hidden_state
            values = hidden[torch.arange(len(sequences), device=device)[:, None], positions]
            vectors.append(F.normalize(values.float(), dim=-1).cpu())
        return torch.cat(vectors)

    def describe(self, graph):
        return self.encode([compact_graph(graph)])


class SpatialRidge:
    """Shared map from a pretrained query state to sixteen original visual patch vectors."""

    def __init__(self, center, support, weights, feature_mean, bias, scale):
        self.center = center
        self.support = support
        self.weights = weights
        self.feature_mean = feature_mean
        self.bias = bias
        self.scale = scale

    @classmethod
    def fit(cls, features, values, valid, ridge):
        center = values.mean(0)
        x = features[valid]
        residual = (values[valid] - center).flatten(0, 1)
        feature_mean = x.mean(0)
        x = (x - feature_mean).flatten(0, 1)
        bias = (values[valid] - center).mean(0)
        y = residual - bias.repeat(valid.sum().item(), 1)
        kernel = x @ x.T
        regularization = ridge * kernel.diag().mean().clamp_min(1e-9)
        weights = torch.linalg.solve(kernel + regularization * torch.eye(len(x), device=x.device), y)
        return cls(center, x, weights, feature_mean, bias, 1.)

    def predict_tiles(self, features):
        return self.center + self.scale * (((features - self.feature_mean) @ self.support.T) @ self.weights + self.bias)

    def reconstruct(self, encoder, graph, positional=True):
        states = encoder.describe(graph).to(self.weights.device)
        features = query_features(states, positional)
        return unpack_field(self.predict_tiles(features))[0]

    def state_dict(self):
        return {k: getattr(self, k).cpu() if torch.is_tensor(getattr(self, k)) else getattr(self, k)
                for k in ('center', 'support', 'weights', 'feature_mean', 'bias', 'scale')}


def query_features(states, positional):
    if positional:
        return states[:, 1:]
    return states[:, :1].expand(-1, len(ANCHORS), -1)

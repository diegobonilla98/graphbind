from dataclasses import dataclass, replace
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .backbones import make_backbone, SigLIP2Backbone
from .config import ModelConfig
from .discrete import GraphBatch, discretize
from .graph_encoder import DirectedGraphEncoder
from .parser import GraphParser, GraphPrediction
from .schema import Vocabulary


@dataclass
class Encoding:
    embedding: Tensor
    graph: GraphBatch | None
    prediction: GraphPrediction | None


class GraphBind(nn.Module):
    def __init__(self, config: ModelConfig, vocabulary: Vocabulary):
        super().__init__()
        self.config = config
        self.vocabulary = vocabulary
        self.backbone = make_backbone(config)
        self.image_parser = GraphParser(self.backbone.image_dim, config, vocabulary)
        self.text_parser = GraphParser(self.backbone.text_dim, replace(config, parser_kind='slots'), vocabulary)
        self.graph_encoder = DirectedGraphEncoder(config, vocabulary)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        if config.mode != "strict":
            self.image_projection = nn.Linear(self.backbone.image_dim, config.output_dim)
            self.text_projection = nn.Linear(self.backbone.text_dim, config.output_dim)
            self.graph_encoder.requires_grad_(False)
        if config.mode == "plain":
            self.image_parser.requires_grad_(False)
            self.text_parser.requires_grad_(False)

    @property
    def device(self):
        return next(self.parameters()).device

    def inputs_to_device(self, values: dict[str, Tensor]):
        return {key: value.to(self.device) for key, value in values.items()}

    def encode_image(self, values, temperature=1.0) -> Encoding:
        tokens = self.backbone.image(values)
        if self.config.mode == "plain":
            return Encoding(F.normalize(self.image_projection(tokens.pooled).float(), dim=-1), None, None)
        prediction = self.image_parser(tokens, image=True)
        graph = discretize(prediction, temperature, self.training, self.config.stochastic_bottleneck)
        embedding = self.graph_encoder(graph) if self.config.mode == "strict" else F.normalize(self.image_projection(tokens.pooled).float(), dim=-1)
        return Encoding(embedding, graph, prediction)

    def encode_text(self, values, temperature=1.0) -> Encoding:
        tokens = self.backbone.text(values)
        if self.config.mode == "plain":
            return Encoding(F.normalize(self.text_projection(tokens.pooled).float(), dim=-1), None, None)
        prediction = self.text_parser(tokens, image=False)
        graph = discretize(prediction, temperature, self.training, self.config.stochastic_bottleneck)
        embedding = self.graph_encoder(graph) if self.config.mode == "strict" else F.normalize(self.text_projection(tokens.pooled).float(), dim=-1)
        return Encoding(embedding, graph, prediction)

    @torch.no_grad()
    def initialize_semantics(self):
        if not self.config.semantic_initialization or not isinstance(self.backbone, SigLIP2Backbone):
            return
        vocabulary = self.vocabulary
        labels = ["empty object", "unknown object"] + list(vocabulary.objects[2:]) + list(vocabulary.attributes) + list(vocabulary.predicates)
        vectors = self.backbone.label_vectors(labels, self.device)
        generator = torch.Generator(device=self.device).manual_seed(1729)
        projection = torch.randn(vectors.shape[-1], self.config.dim, device=self.device, generator=generator) / math.sqrt(self.config.dim)
        codes = F.normalize(vectors @ projection, dim=-1)
        no, na = len(vocabulary.objects), len(vocabulary.attributes)
        self.graph_encoder.object_embedding.copy_(codes[:no])
        self.graph_encoder.attribute_embedding.copy_(codes[no:no + na])
        self.graph_encoder.relation_embedding.copy_(codes[no + na:])
        for parser in [self.image_parser, self.text_parser]:
            parser.object_head.weight.copy_(codes[:no])
            parser.attribute_head.weight.copy_(codes[no:no + na])

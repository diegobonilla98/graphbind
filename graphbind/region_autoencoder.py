from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .schema import Edge, Node, SceneGraph, Vocabulary


def nnpu_risk(positive_logits: Tensor, unlabeled_logits: Tensor, prior: Tensor) -> Tensor:
    if positive_logits.ndim != 1 or unlabeled_logits.ndim != 1 or not len(positive_logits) or not len(unlabeled_logits):
        raise ValueError('PU risk requires nonempty positive and unlabeled samples')
    if prior.numel() != 1 or not 0 < float(prior.detach()) < 1:
        raise ValueError('PU class prevalence must be strictly between zero and one')
    positive = prior * F.softplus(-positive_logits.float()).mean()
    negative = F.softplus(unlabeled_logits.float()).mean() - prior * F.softplus(positive_logits.float()).mean()
    return positive + negative.clamp_min(0)


def population_pu_risk(positive_logits: Tensor, positive_classes: Tensor, unlabeled_logits: Tensor,
                       prevalence: Tensor, population: int, reporting_multiplier: Tensor,
                       observed: Tensor) -> Tensor:
    classes = len(prevalence)
    if unlabeled_logits.ndim != 2 or unlabeled_logits.shape[1] != classes or population < 1:
        raise ValueError('Population PU risk requires a nonempty sampling population and class-compatible logits')
    positive = unlabeled_logits.new_zeros(classes, dtype=torch.float32)
    correction = torch.zeros_like(positive)
    positive.scatter_add_(0, positive_classes, F.softplus(-positive_logits.float()))
    correction.scatter_add_(0, positive_classes, F.softplus(positive_logits.float()))
    positive = reporting_multiplier * positive / population
    correction = reporting_multiplier * correction / population
    negative = (F.softplus(unlabeled_logits.float()).mean(0) - correction).clamp_min(0)
    values = (positive + negative) / prevalence.clamp_min(1e-6)
    return values[observed].mean() if bool(observed.any()) else values.sum() * 0


@dataclass
class RegionPrediction:
    objects: Tensor
    attributes: Tensor
    states: Tensor
    boxes: Tensor
    native_objects: Tensor | None = None


class RegionParser(nn.Module):
    def __init__(self, vocabulary: Vocabulary, pretrained_weights: Tensor, pretrained_bias: Tensor,
                 label_vectors: dict[str, Tensor], dim: int = 128):
        super().__init__()
        classes, channels = len(vocabulary.objects), label_vectors['objects'].shape[-1]
        if pretrained_weights.shape != (3, classes, 256) or pretrained_bias.shape != (3, classes):
            raise ValueError('Region parser needs explicitly mapped pretrained three-scale classifier weights')
        self.vocabulary = vocabulary
        self.native_retention_weight = 0.
        self.pu_population_scope = 'full_inventory'
        self.register_buffer('native_weight', pretrained_weights.clone().float())
        self.register_buffer('native_bias', pretrained_bias.clone().float())
        self.project = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, dim), nn.GELU())
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 4, dropout=0., batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.geometry = nn.Linear(4, dim, bias=False)
        self.object_residual = nn.Linear(dim, classes)
        nn.init.zeros_(self.object_residual.weight)
        nn.init.zeros_(self.object_residual.bias)
        self.attribute_head = nn.Linear(dim, len(vocabulary.attributes))
        self.subject = nn.Linear(dim, dim)
        self.object_role = nn.Linear(dim, dim)
        self.relation_head = nn.Sequential(nn.Linear(dim * 4 + 4, dim), nn.GELU(), nn.Linear(dim, len(vocabulary.predicates)))
        self.register_buffer('attribute_semantics', label_vectors['attributes'].float())
        self.register_buffer('relation_semantics', label_vectors['predicates'].float())
        self.attribute_alignment = nn.Linear(dim, channels, bias=False)
        self.relation_alignment = nn.Linear(dim, channels, bias=False)

    def forward(self, features: Tensor, boxes: Tensor, native_evidence: tuple[Tensor, Tensor] | None = None) -> RegionPrediction:
        if features.ndim != 2 or features.shape != (len(boxes), 768) or boxes.shape != (len(features), 4) or not len(features):
            raise ValueError('Region parser expects every region as [N,768] features and [N,4] boxes')
        if not torch.isfinite(features).all() or not torch.isfinite(boxes).all():
            raise ValueError('Region inputs must be finite')
        native = torch.einsum('nsd,scd->nsc', features.reshape(-1, 3, 256).float(), self.native_weight)
        native = (native + self.native_bias[None]).logsumexp(1) - math.log(3)
        h = self.project(features) + self.geometry(boxes)
        h = self.context(h[None])[0]
        if native_evidence is not None:
            ids, confidence = native_evidence
            if ids.shape != (len(features),) or confidence.shape != ids.shape or (confidence < 0).any() or (confidence > 1).any():
                raise ValueError('Native detector evidence requires one valid category/probability per region')
            probabilities = native.softmax(-1) * (1 - confidence[:, None])
            probabilities = probabilities.scatter_add(1, ids[:, None], confidence[:, None])
            native = probabilities.clamp_min(1e-12).log()
        objects = native + self.object_residual(h).float()
        objects = objects.clone()
        objects[:, 0] = -1e4
        attrs = self.attribute_head(h).float() + F.normalize(self.attribute_alignment(h).float(), dim=-1) @ self.attribute_semantics.T
        return RegionPrediction(objects, attrs, h, boxes, native.detach())

    def edges(self, prediction: RegionPrediction, pairs: Tensor) -> Tensor:
        if pairs.ndim != 2 or pairs.shape[-1] != 2 or (pairs[:, 0] == pairs[:, 1]).any():
            raise ValueError('Relations require directed distinct instance endpoint pairs')
        s, o = pairs.unbind(-1)
        hs, ho = self.subject(prediction.states[s]), self.object_role(prediction.states[o])
        delta = prediction.boxes[o] - prediction.boxes[s]
        hidden = self.relation_head[1](self.relation_head[0](torch.cat([hs, ho, hs * ho, hs - ho, delta], -1)))
        return self.relation_head[2](hidden).float() + F.normalize(self.relation_alignment(hidden).float(), dim=-1) @ self.relation_semantics.T


def uniform_pairs(nodes: int, count: int, device: str | torch.device) -> Tensor:
    if nodes < 2:
        return torch.empty(0, 2, dtype=torch.long, device=device)
    s = torch.randint(nodes, (count,), device=device)
    o = torch.randint(nodes - 1, (count,), device=device)
    o = o + (o >= s)
    return torch.stack([s, o], -1)


def region_supervision(parser: RegionParser, prediction: RegionPrediction, graph: SceneGraph,
                       assignment: dict[str, int], priors: dict[str, Tensor], unlabeled_pairs: int = 512) -> tuple[Tensor, dict]:
    vocabulary, device = parser.vocabulary, prediction.objects.device
    indices = torch.tensor([assignment[n.id] for n in graph.nodes], dtype=torch.long, device=device)
    labels = torch.tensor([vocabulary.object_id(n.label) for n in graph.nodes], dtype=torch.long, device=device)
    loss_obj = F.cross_entropy(prediction.objects[indices], labels) if len(labels) else prediction.objects.sum() * 0
    native_kl = loss_obj * 0
    if parser.native_retention_weight > 0:
        if prediction.native_objects is None:
            raise ValueError('Native knowledge retention requires fixed pretrained category evidence')
        unmatched = torch.ones(len(prediction.objects), dtype=torch.bool, device=device)
        unmatched[indices] = False
        if bool(unmatched.any()):
            current = prediction.objects[unmatched].float().log_softmax(-1)
            reference_logits = prediction.native_objects[unmatched].float().clone()
            reference_logits[:, 0] = -1e4
            reference = reference_logits.log_softmax(-1)
            native_kl = (reference.exp() * (reference - current)).sum(-1).mean()
        loss_obj = loss_obj + parser.native_retention_weight * native_kl
    attr_indices, attr_classes = [], []
    for n in graph.nodes:
        for attribute in n.attributes:
            attr_indices.append(assignment[n.id])
            attr_classes.append(vocabulary.attribute_id(attribute))
    attr_classes = torch.tensor(attr_classes, dtype=torch.long, device=device)
    attr_indices = torch.tensor(attr_indices, dtype=torch.long, device=device)
    attr_values = prediction.attributes[attr_indices, attr_classes]
    scope_indices = indices if parser.pu_population_scope == 'source_instances' else torch.arange(len(prediction.objects), device=device)
    loss_attr = population_pu_risk(attr_values, attr_classes, prediction.attributes[scope_indices], priors['attributes'],
        len(scope_indices), priors.get('attribute_reporting_multiplier', torch.ones_like(priors['attributes'])),
        priors.get('attribute_observed', torch.ones_like(priors['attributes'], dtype=torch.bool))) if len(scope_indices) else loss_obj * 0
    negative_attrs = [(assignment[n.id], vocabulary.attribute_id(a)) for n in graph.nodes for a in n.absent_attributes]
    if negative_attrs:
        index = torch.tensor(negative_attrs, device=device)
        loss_attr = loss_attr + F.softplus(prediction.attributes[index[:, 0], index[:, 1]]).mean()
    known = [e for e in graph.edges if e.status == 'present']
    random_pairs = uniform_pairs(len(scope_indices), unlabeled_pairs, device)
    if len(scope_indices) > 1:
        random_pairs = scope_indices[random_pairs]
        positive_pairs = torch.tensor([[assignment[e.source], assignment[e.target]] for e in known], device=device)
        positive_pairs = positive_pairs.long().reshape(-1, 2)
        values = parser.edges(prediction, positive_pairs) if known else prediction.attributes.new_empty(0, len(vocabulary.predicates))
        unlabeled = parser.edges(prediction, random_pairs)
        classes = torch.tensor([vocabulary.predicate_id(e.predicate) for e in known], dtype=torch.long, device=device)
        positive_values = values[torch.arange(len(known), device=device), classes]
        loss_rel = population_pu_risk(positive_values, classes, unlabeled, priors['predicates'],
            len(scope_indices) * (len(scope_indices) - 1),
            priors.get('predicate_reporting_multiplier', torch.ones_like(priors['predicates'])),
            priors.get('predicate_observed', torch.ones_like(priors['predicates'], dtype=torch.bool)))
    else:
        loss_rel = loss_obj * 0
    negative_edges = [e for e in graph.edges if e.status == 'absent']
    if negative_edges:
        pairs = torch.tensor([[assignment[e.source], assignment[e.target]] for e in negative_edges], device=device)
        logits = parser.edges(prediction, pairs)
        predicates = torch.tensor([vocabulary.predicate_id(e.predicate) for e in negative_edges], device=device)
        loss_rel = loss_rel + F.softplus(logits[torch.arange(len(pairs), device=device), predicates]).mean()
    total = loss_obj + loss_attr + loss_rel
    return total, {'object_loss': float(loss_obj.detach()), 'attribute_pu_risk': float(loss_attr.detach()),
        'native_unmatched_object_kl': float(native_kl.detach()),
        'relation_pu_risk': float(loss_rel.detach()), 'annotated_object_accuracy': float((prediction.objects[indices].argmax(-1) == labels).float().mean()) if len(labels) else 0.,
        'supervised_nodes': len(graph.nodes), 'supervised_edges': len(known), 'inventory_nodes': len(prediction.objects),
        'truncated_nodes': 0, 'truncated_edges': 0}


def decode_region_graph(parser: RegionParser, prediction: RegionPrediction, chunk_pairs: int = 4096,
                        sample: bool = False) -> tuple[SceneGraph, Tensor]:
    vocabulary, device = parser.vocabulary, prediction.objects.device
    category = torch.distributions.Categorical(logits=prediction.objects.float())
    ids = category.sample() if sample else prediction.objects.argmax(-1)
    attr_distribution = torch.distributions.Bernoulli(logits=prediction.attributes.float())
    attrs = attr_distribution.sample() if sample else (prediction.attributes > 0).float()
    logp = category.log_prob(ids).sum() + attr_distribution.log_prob(attrs).sum()
    nodes = [Node(id=f'n{i}', label='unknow' if int(k) == 1 else vocabulary.objects[int(k)],
        attributes=[vocabulary.attributes[a] for a in attrs[i].nonzero().flatten().tolist()]) for i, k in enumerate(ids)]
    edges = []
    n = len(nodes)
    for start in range(0, n * n, chunk_pairs):
        linear = torch.arange(start, min(n * n, start + chunk_pairs), device=device)
        pairs = torch.stack([linear // n, linear % n], -1)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        if not len(pairs):
            continue
        logits = parser.edges(prediction, pairs)
        distribution = torch.distributions.Bernoulli(logits=logits)
        values = distribution.sample() if sample else (logits > 0).float()
        logp = logp + distribution.log_prob(values).sum()
        selected = values.nonzero().tolist()
        endpoints = pairs.tolist()
        edges.extend(Edge(source=f'n{endpoints[i][0]}', target=f'n{endpoints[i][1]}', predicate=vocabulary.predicates[p]) for i, p in selected)
    return SceneGraph(nodes=nodes, edges=edges), logp


def graph_fact_texts(graph: SceneGraph) -> tuple[list[str], list[str]]:
    descriptions = {n.id: ' '.join([*sorted(set(n.attributes)), 'unidentified object' if n.label == 'unknow' else n.label]) for n in graph.nodes}
    nodes = [f'a photo of a {descriptions[n.id]}' for n in graph.nodes]
    edges = [f'a {descriptions[e.source]} {e.predicate} a {descriptions[e.target]}' for e in graph.edges if e.status == 'present']
    return nodes, edges


class PretrainedGraphReconstructor(nn.Module):
    def __init__(self, vocabulary: Vocabulary, label_vectors: dict[str, Tensor], dim: int = 128, fact_mode: str = 'literal_contextual'):
        super().__init__()
        self.vocabulary = vocabulary
        if fact_mode not in {'literal_contextual', 'factorized_cached'}:
            raise ValueError('Graph fact mode must explicitly select literal_contextual or factorized_cached')
        self.fact_mode = fact_mode
        channels = label_vectors['objects'].shape[-1]
        for name in ['objects', 'attributes', 'predicates']:
            self.register_buffer(name, label_vectors[name].clone().float())
        self.project = nn.Linear(channels, dim)
        self.outgoing = nn.ModuleList([nn.Linear(dim * 3, dim) for _ in range(2)])
        self.incoming = nn.ModuleList([nn.Linear(dim * 3, dim) for _ in range(2)])
        self.edge_project = nn.Linear(channels, dim)
        self.residual = nn.Linear(dim, channels)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.semantic_readout = nn.Linear(channels, channels)
        nn.init.eye_(self.semantic_readout.weight)
        nn.init.zeros_(self.semantic_readout.bias)
        self.edge_weight = nn.Parameter(torch.tensor(0.))
        self.semantic_attention = nn.Linear(channels, 1)
        nn.init.zeros_(self.semantic_attention.weight)
        nn.init.zeros_(self.semantic_attention.bias)
        self.count_readout = nn.Linear(2, channels, bias=False)
        nn.init.zeros_(self.count_readout.weight)

    def forward(self, graph: SceneGraph, fact_encoder) -> Tensor:
        graph = graph.symbols_only()
        if not graph.nodes:
            raise ValueError('Region graph reconstruction requires a retained node inventory')
        texts, edge_texts = graph_fact_texts(graph)
        if self.fact_mode == 'factorized_cached':
            descriptions = {n.id: 'unidentified object' if n.label == 'unknow' else n.label for n in graph.nodes}
            atoms = [[f'a photo of a {descriptions[n.id]}'] + [f'a photo of a {a} {descriptions[n.id]}' for a in sorted(set(n.attributes))] for n in graph.nodes]
            unique = list(dict.fromkeys(t for group in atoms for t in group))
            encoded = fact_encoder(unique).to(self.objects.device).float().clone()
            indices = {text: i for i, text in enumerate(unique)}
            node_facts = torch.stack([encoded[[indices[t] for t in group]].mean(0) for group in atoms])
            edge_texts = [f'a {descriptions[e.source]} {e.predicate} a {descriptions[e.target]}' for e in graph.edges if e.status == 'present']
        else:
            node_facts = fact_encoder(texts).to(self.objects.device).float().clone()
        weights = self.semantic_attention(node_facts).float().softmax(0)
        semantic = (node_facts * weights).sum(0)
        if edge_texts:
            frequency = Counter(edge_texts)
            edge_atoms = fact_encoder(list(frequency)).to(self.objects.device).float().clone()
            counts = edge_atoms.new_tensor(list(frequency.values()))
            semantic = semantic + self.edge_weight.sigmoid() * (edge_atoms * counts[:, None]).sum(0) / counts.sum()
        ids = torch.tensor([self.vocabulary.object_id(n.label) for n in graph.nodes], device=self.objects.device)
        x = self.objects[ids].clone()
        for i, node in enumerate(graph.nodes):
            if node.attributes:
                x[i] = x[i] + self.attributes[[self.vocabulary.attribute_id(a) for a in node.attributes]].mean(0)
        h = self.project(x)
        mapping = {n.id: i for i, n in enumerate(graph.nodes)}
        edges = [e for e in graph.edges if e.status == 'present']
        if edges:
            s = torch.tensor([mapping[e.source] for e in edges], device=h.device)
            o = torch.tensor([mapping[e.target] for e in edges], device=h.device)
            p = torch.tensor([self.vocabulary.predicate_id(e.predicate) for e in edges], device=h.device)
            e = self.edge_project(self.predicates[p])
            for incoming, outgoing in zip(self.incoming, self.outgoing):
                messages = torch.cat([h[s], e, h[o]], -1)
                received, sent = torch.zeros_like(h), torch.zeros_like(h)
                received.index_add_(0, o, F.gelu(incoming(messages)).to(h.dtype))
                sent.index_add_(0, s, F.gelu(outgoing(messages)).to(h.dtype))
                degree_in = torch.bincount(o, minlength=len(h)).clamp_min(1).sqrt()[:, None]
                degree_out = torch.bincount(s, minlength=len(h)).clamp_min(1).sqrt()[:, None]
                h = F.layer_norm(h + received / degree_in + sent / degree_out, (h.shape[-1],))
        counts = h.new_tensor([len(graph.nodes), len(edges)]).log1p()
        return self.semantic_readout(F.normalize(semantic, dim=0)) + self.residual(h.mean(0)) + self.count_readout(counts)

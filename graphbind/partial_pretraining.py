from dataclasses import dataclass
import math
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .backbones import TokenBatch
from .discrete import hard_object_ids
from .matching import box_giou
from .parser import GraphParser
from .schema import SceneGraph, Vocabulary
from .symbolic_matching import partial_assignment


@dataclass(frozen=True)
class SymbolPrior:
    mode: str = 'positive_with_symbol_prior'
    scope: str = 'all_slots'
    null_probability: float = .95
    attributes_per_node: float = 3.
    outgoing_edges_per_node: float = 2.
    object_weight: float = 1.
    attribute_weight: float = .05
    relation_weight: float = .05

    def __post_init__(self):
        if self.mode not in {'positive_only', 'positive_with_symbol_prior'}:
            raise ValueError('Unknown partial-supervision objective mode')
        if self.scope not in {'all_slots', 'expected_active'}:
            raise ValueError('Prior scope must be all_slots or expected_active')
        if not 0 < self.null_probability < 1 or min(self.attributes_per_node, self.outgoing_edges_per_node) <= 0:
            raise ValueError('Symbol priors must have nonzero, nonunit probabilities')
        if min(self.object_weight, self.attribute_weight, self.relation_weight) < 0:
            raise ValueError('Prior weights must be nonnegative')

    def probabilities(self, slots: int, vocabulary: Vocabulary) -> tuple[float, float]:
        return (min(.25, self.attributes_per_node / len(vocabulary.attributes)),
            min(.25, self.outgoing_edges_per_node / max(1, slots - 1) / len(vocabulary.predicates)))


def bernoulli_prior_kl(logits: Tensor, probability: float) -> Tensor:
    if not 0 < probability < 1:
        raise ValueError('A probability prior cannot be an absent-label target')
    values = logits.float()
    p = values.sigmoid()
    return p * (F.logsigmoid(values) - math.log(probability)) + (1 - p) * (F.logsigmoid(-values) - math.log1p(-probability))


@torch.no_grad()
def initialize_symbol_prior(parser: GraphParser, vocabulary: Vocabulary, prior: SymbolPrior):
    probability = torch.full_like(parser.object_head.bias, (1 - prior.null_probability) / (len(vocabulary.objects) - 1))
    probability[0] = prior.null_probability
    parser.object_head.bias.copy_(probability.log())
    attribute, relation = prior.probabilities(len(parser.queries), vocabulary)
    parser.attribute_head.bias.fill_(math.log(attribute / (1 - attribute)))
    parser.relation_head[-1].bias.fill_(math.log(relation / (1 - relation)))
    if parser.kind in {'spatial_presence', 'spatial_order'}:
        parser.presence_head.weight.zero_()
        parser.presence_head.bias.fill_(math.log((1 - prior.null_probability) / prior.null_probability))


def partial_objective(parser: GraphParser, batch: TokenBatch, graph: SceneGraph, vocabulary: Vocabulary,
                      prior: SymbolPrior, chunk_rows: int = 16, checkpoint_rows: bool = True,
                      matching_cost: str = 'legacy', box_loss_mode: str = 'legacy',
                      box_loss_weight: float = 1.) -> tuple[Tensor, dict]:
    if not math.isfinite(box_loss_weight) or box_loss_weight < 0:
        raise ValueError('Box loss weight must be finite and nonnegative')
    if box_loss_mode not in {'legacy', 'detr'}:
        raise ValueError('Box supervision must be legacy or detr')
    if len(batch.tokens) != 1 or chunk_rows < 1:
        raise ValueError('Streamed partial pretraining requires batch size one and positive row chunks')
    if graph.nodes_complete or graph.edges_complete or any(n.attributes_complete for n in graph.nodes):
        raise ValueError('Use the general supervised objective for complete annotation scopes')
    h, boxes = parser.encode_states(batch)
    objects, presence_logits = parser.classify(h)
    attributes = parser.attribute_head(h)
    slots = h.shape[1]
    if len(graph.nodes) > slots:
        raise ValueError('Graph exceeds parser capacity; refusing truncation')
    assignment = partial_assignment(parser, h, boxes, objects, attributes, graph, vocabulary, matching_cost, chunk_rows)
    predicted, targets = assignment.predicted, assignment.target
    labels = torch.tensor([vocabulary.object_id(graph.nodes[i].label) for i in targets.tolist()], device=h.device)
    zero = h.sum() * 0
    node_loss = F.cross_entropy(objects[0, predicted].float(), labels) if len(labels) else zero
    identities = {graph.nodes[t].id: p for p, t in zip(predicted.tolist(), targets.tolist())}
    attribute_known = torch.zeros_like(attributes, dtype=torch.bool)
    attr_indices, attr_values = [], []
    for node in graph.nodes:
        for name in node.attributes:
            attr_indices.append((identities[node.id], vocabulary.attribute_id(name)))
            attr_values.append(1.)
        for name in node.absent_attributes:
            attr_indices.append((identities[node.id], vocabulary.attribute_id(name)))
            attr_values.append(0.)
    if attr_indices:
        indices = torch.tensor(attr_indices, device=h.device)
        values = torch.tensor(attr_values, device=h.device)
        attribute_known[0, indices[:, 0], indices[:, 1]] = True
        attr_logits = attributes[0, indices[:, 0], indices[:, 1]].float()
        attr_loss = F.binary_cross_entropy_with_logits(attr_logits, values, pos_weight=values.new_tensor(2.))
        attr_positive = values.bool()
        attr_recall = ((attr_logits.detach() > 0) & attr_positive).sum() / attr_positive.sum().clamp_min(1)
        attr_probability = (attr_logits.detach().sigmoid() * attr_positive).sum() / attr_positive.sum().clamp_min(1)
    else:
        attr_loss, attr_recall, attr_probability = zero, zero.detach(), zero.detach()
    box_terms = []
    for node in graph.nodes:
        if node.box is not None and box_loss_weight:
            prediction = boxes[0, identities[node.id]].float()
            target = prediction.new_tensor(node.box)
            if box_loss_mode == 'detr':
                center_size = torch.cat([(prediction[:2] + prediction[2:]) / 2, prediction[2:] - prediction[:2]])
                truth = torch.cat([(target[:2] + target[2:]) / 2, target[2:] - target[:2]])
                box_terms.append(5 * (center_size - truth).abs().sum() + 2 * (1 - box_giou(prediction, target)))
            else:
                box_terms.append(2 * (prediction - target).abs().mean() + 1 - box_giou(prediction, target))
    box_loss = torch.stack(box_terms).mean() if box_terms else zero
    attribute_probability, relation_probability = prior.probabilities(slots, vocabulary)
    object_p = objects.float().softmax(-1)
    presence = (1 - object_p[..., 0]).detach()
    prior_nodes = presence.sum().clamp_min(1) if prior.scope == 'expected_active' else h.new_tensor(float(slots))
    if prior.scope == 'expected_active':
        relation_probability = min(.25, prior.outgoing_edges_per_node / max(1., float(prior_nodes) - 1) / len(vocabulary.predicates))
    reference = objects.new_full((objects.shape[-1],), (1 - prior.null_probability) / (objects.shape[-1] - 1), dtype=torch.float32)
    reference[0] = prior.null_probability
    unmatched = torch.ones(slots, dtype=torch.bool, device=h.device)
    unmatched[predicted] = False
    object_kl_values = (object_p * (objects.float().log_softmax(-1) - reference.log())).sum(-1)[0]
    if presence_logits is not None:
        object_kl_values = bernoulli_prior_kl(presence_logits, 1 - prior.null_probability)[0]
    object_prior = object_kl_values[unmatched].mean() if bool(unmatched.any()) else zero
    attribute_presence = presence[..., None] if prior.scope == 'expected_active' else torch.ones_like(presence[..., None])
    attribute_prior = (bernoulli_prior_kl(attributes, attribute_probability) * ~attribute_known * attribute_presence).sum() / prior_nodes
    known = [(identities[e.source], identities[e.target], vocabulary.predicate_id(e.predicate), float(e.status == 'present'))
        for e in graph.edges if e.status != 'uncertain']
    known_positive = sum(int(t[3]) for t in known)
    known_count = len(known)
    relation_terms, prior_terms, telemetry = [], [], []
    hard_active = hard_object_ids(objects.detach(), presence_logits.detach() if presence_logits is not None else None)[0] != 0
    for start in range(0, slots, chunk_rows):
        end = min(slots, start + chunk_rows)
        local = [t for t in known if start <= t[0] < end]
        local_indices = torch.tensor([t[:3] for t in local], device=h.device, dtype=torch.long).reshape(-1, 3)
        local_values = torch.tensor([t[3] for t in local], device=h.device)
        def block(states, geometry, start=start, end=end, indices=local_indices, values=local_values):
            logits = parser.relation_rows(states, geometry, start, end, True)
            legal = torch.arange(start, end, device=h.device)[:, None] != torch.arange(slots, device=h.device)[None]
            unknown = legal[None, :, :, None].expand_as(logits).clone()
            supervised = logits.sum() * 0
            probability_sum, recalled, ranked = supervised.detach(), supervised.detach(), supervised.detach()
            if len(indices):
                s, o, p = indices.unbind(-1)
                scored = logits[0, s - start, o, p].float()
                supervised = F.binary_cross_entropy_with_logits(scored, values, pos_weight=values.new_tensor(2.), reduction='sum')
                unknown[0, s - start, o, p] = False
                probability_sum = (scored.detach().sigmoid() * values).sum()
                recalled = ((scored.detach() > 0) * values).sum()
                best = logits[0, s - start, o].detach().topk(min(5, len(vocabulary.predicates)), -1).indices
                ranked = ((best == p[:, None]).any(-1) * values).sum()
            pair_presence = presence[:, start:end, None, None] * presence[:, None, :, None] if prior.scope == 'expected_active' else 1.
            regularized = unknown.clone()
            if parser.structured_predicate_ids:
                regularized[..., list(parser.structured_predicate_ids)] = False
            penalty = (bernoulli_prior_kl(logits, relation_probability) * regularized * pair_presence).sum() / prior_nodes
            probabilities = logits.detach().float().sigmoid()
            active_pairs = hard_active[start:end, None] & hard_active[None] & legal
            measurements = torch.cat([torch.stack([probabilities.sum() - probabilities[0, ~legal].sum(),
                (logits.detach()[0] > 0).mul(active_pairs[..., None]).sum().float(), probability_sum, recalled,
                (probabilities * unknown).sum(), ranked]),
                ((logits.detach() > 0) * legal[None, :, :, None]).sum((0, 1, 2)).float()])
            return supervised, penalty, measurements
        if checkpoint_rows and torch.is_grad_enabled():
            supervised, penalty, measurements = checkpoint(block, h, boxes, use_reentrant=False)
        else:
            supervised, penalty, measurements = block(h, boxes)
        relation_terms.append(supervised)
        prior_terms.append(penalty)
        telemetry.append(measurements)
    relation_loss = torch.stack(relation_terms).sum() / max(1, known_count)
    relation_prior = torch.stack(prior_terms).sum()
    regularization = prior.object_weight * object_prior + prior.attribute_weight * attribute_prior + prior.relation_weight * relation_prior
    if prior.mode == 'positive_only':
        regularization = regularization * 0
    loss = node_loss + attr_loss + relation_loss + box_loss_weight * box_loss + regularization
    totals = torch.stack(telemetry).sum(0)
    metrics = torch.stack([loss.detach(), node_loss.detach(), attr_loss.detach(), relation_loss.detach(), box_loss.detach(),
        regularization.detach(), object_prior.detach(), attribute_prior.detach(), relation_prior.detach(),
        (1 - object_p[..., 0]).detach().sum(), hard_active.sum().float(), attributes.detach().float().sigmoid().mean(),
        totals[0] / max(1, slots * (slots - 1) * len(vocabulary.predicates)), totals[1],
        attr_recall, attr_probability, totals[3] / max(1, known_positive), totals[2] / max(1, known_positive),
        totals[4] / max(1, slots * (slots - 1) * len(vocabulary.predicates) - known_count),
        totals[5] / max(1, known_positive), totals[6:].max() / max(1, slots * (slots - 1)),
        ((attributes.detach().float().sigmoid() * ~attribute_known).sum() / (~attribute_known).sum().clamp_min(1)),
        (attributes.detach() > 0).float().mean((0, 1)).max(),
        (objects[0, predicted, 1:].detach().argmax(-1) + 1 == labels).float().mean() if len(labels) else zero.detach()])
    names = ['loss', 'nodes', 'attributes', 'relations', 'boxes', 'prior_penalty', 'object_prior_kl', 'attribute_prior_kl',
        'relation_prior_kl', 'expected_nodes', 'hard_nodes', 'attribute_mean_probability', 'relation_mean_probability',
        'hard_edges', 'annotated_attribute_recall', 'annotated_attribute_probability', 'annotated_edge_recall', 'annotated_edge_probability',
        'unannotated_relation_mean_probability', 'annotated_predicate_top5_recall', 'maximum_predicate_pair_fraction',
        'unannotated_attribute_mean_probability', 'maximum_attribute_slot_fraction', 'matched_conditional_object_accuracy']
    result = dict(zip(names, metrics.cpu().tolist()))
    result.update(annotated_nodes=len(graph.nodes), annotated_attributes=sum(len(n.attributes) for n in graph.nodes),
        annotated_edges=known_count, evaluated_relation_pairs=slots * (slots - 1), truncated_nodes=0, truncated_edges=0,
        structured_spatial_predicates=len(parser.structured_predicate_ids))
    return loss, result

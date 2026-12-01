import torch
from torch import Tensor
import torch.nn.functional as F
from .order_policy import sample_ordered_policy
from .discrete import GraphBatch
from .matching import box_giou, match_graph
from .parser import GraphPrediction
from .schema import SceneGraph, Vocabulary


def positive_mask(groups: list[str], device) -> Tensor:
    return torch.tensor([[a == b for b in groups] for a in groups], dtype=torch.bool, device=device)


def multipositive_infonce(image: Tensor, text: Tensor, groups: list[str], logit_scale: Tensor) -> Tensor:
    if len(image) != len(text) or len(groups) != len(image):
        raise ValueError("InfoNCE expects aligned image/text batches and group IDs")
    if len(set(groups)) < 2:
        return (image.sum() + text.sum()) * 0
    scores = image.float() @ text.float().T * logit_scale.float().clamp(max=4.60517).exp()
    positives = positive_mask(groups, scores.device)
    row = torch.logsumexp(scores, -1) - torch.logsumexp(scores.masked_fill(~positives, -torch.inf), -1)
    column = torch.logsumexp(scores, 0) - torch.logsumexp(scores.masked_fill(~positives, -torch.inf), 0)
    return (row.mean() + column.mean()) / 2


def counterfactual_margin(image: Tensor, text: Tensor, negative: Tensor, owners: Tensor, margin: float = 0.15) -> Tensor:
    if len(owners) == 0:
        return image.sum() * 0
    positive_scores = (image[owners] * text[owners]).sum(-1)
    negative_scores = (image[owners] * negative).sum(-1)
    return F.softplus((margin + negative_scores - positive_scores) * 10).mean() / 10


def masked_bce(logits: Tensor, targets: Tensor, known: Tensor, positive_weight: float = 2.0) -> Tensor:
    if not bool(known.any()):
        return logits.sum() * 0
    values = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none", pos_weight=logits.new_tensor(positive_weight).float())
    return (values * known).sum() / known.sum().clamp_min(1)


def graph_supervision(prediction: GraphPrediction, graphs: list[SceneGraph], vocabulary: Vocabulary, image: bool) -> tuple[Tensor, dict]:
    device = prediction.objects.device
    batch, slots, _ = prediction.objects.shape
    node_targets = torch.zeros(batch, slots, dtype=torch.long, device=device)
    node_known = torch.zeros(batch, slots, dtype=torch.bool, device=device)
    attr_targets = torch.zeros_like(prediction.attributes)
    attr_known = torch.zeros_like(prediction.attributes, dtype=torch.bool)
    edge_targets = torch.zeros_like(prediction.relations)
    edge_known = torch.zeros_like(prediction.relations, dtype=torch.bool)
    box_losses = []
    for b, graph in enumerate(graphs):
        assignment = match_graph(prediction, b, graph, vocabulary, image)
        if graph.nodes_complete:
            node_known[b] = True
        ids = {}
        for p, t in zip(assignment.predicted.tolist(), assignment.target.tolist()):
            node = graph.nodes[t]
            ids[node.id] = p
            node_targets[b, p] = vocabulary.object_id(node.label)
            node_known[b, p] = True
            if node.attributes_complete:
                attr_known[b, p] = True
            for attribute in node.attributes:
                a = vocabulary.attribute_id(attribute)
                attr_targets[b, p, a], attr_known[b, p, a] = 1, True
            for attribute in node.absent_attributes:
                attr_known[b, p, vocabulary.attribute_id(attribute)] = True
            if image and node.box is not None:
                target_box = torch.tensor(node.box, device=device)
                predicted_box = prediction.boxes[b, p].float()
                box_losses.append(2 * (predicted_box - target_box).abs().mean() + 1 - box_giou(predicted_box, target_box))
        if graph.edges_complete:
            for p in ids.values():
                for q in ids.values():
                    if p != q:
                        edge_known[b, p, q] = True
        for edge in graph.edges:
            p, q, r = ids[edge.source], ids[edge.target], vocabulary.predicate_id(edge.predicate)
            edge_targets[b, p, q, r] = float(edge.status == "present")
            edge_known[b, p, q, r] = edge.status != "uncertain"
    node_values = F.cross_entropy(prediction.objects.float().transpose(1, 2), node_targets, reduction="none")
    weights = torch.where(node_targets == 0, 0.2, 1.0) * node_known
    node_loss = (node_values * weights).sum() / weights.sum().clamp_min(1)
    attr_loss = masked_bce(prediction.attributes, attr_targets, attr_known)
    relation_loss = masked_bce(prediction.relations, edge_targets, edge_known)
    box_loss = torch.stack(box_losses).mean() if box_losses else prediction.boxes.sum() * 0
    total = node_loss + attr_loss + relation_loss + box_loss
    return total, {"nodes": float(node_loss.detach()), "attributes": float(attr_loss.detach()), "relations": float(relation_loss.detach()), "boxes": float(box_loss.detach()), "known_edges": int(edge_known.sum())}


def complexity_penalty(prediction: GraphPrediction) -> Tensor:
    presence = 1 - prediction.objects.float().softmax(-1)[..., 0]
    valid = presence[:, :, None] * presence[:, None, :]
    valid = valid * (1 - torch.eye(presence.shape[1], device=presence.device))[None]
    return presence.mean() + (prediction.relations.float().sigmoid() * valid[..., None]).mean() + (prediction.attributes.float().sigmoid() * presence[..., None]).mean()


def graph_consistency(prediction: GraphPrediction, vocabulary: Vocabulary) -> Tensor:
    p = prediction.relations.float().sigmoid()
    presence = (1 - prediction.objects.float().softmax(-1)[..., 0]).detach()
    mask = presence[:, :, None] * presence[:, None, :]
    mask = mask * (1 - torch.eye(mask.shape[-1], device=mask.device))[None]
    penalties = []
    for predicate in vocabulary.symmetric_predicates:
        index = vocabulary.predicate_id(predicate)
        penalties.append(((p[..., index] - p[..., index].transpose(1, 2)).square() * mask).mean())
    for first, second in vocabulary.inverse_pairs:
        i, j = vocabulary.predicate_id(first), vocabulary.predicate_id(second)
        penalties.append(((p[..., i] - p[..., j].transpose(1, 2)).square() * mask).mean())
    for predicate in vocabulary.acyclic_predicates:
        a = p[..., vocabulary.predicate_id(predicate)] * mask
        n = a.shape[-1]
        penalties.append((torch.matrix_exp(a.square()).diagonal(dim1=-2, dim2=-1).sum(-1) - n).clamp_min(0).mean() / n)
    return torch.stack(penalties).mean() if penalties else p.sum() * 0


def sample_graph_policy(prediction: GraphPrediction) -> tuple[GraphBatch, Tensor]:
    if prediction.structured_order:
        graph, logp, _ = sample_ordered_policy(prediction)
        return graph, logp
    objects_distribution = torch.distributions.Categorical(logits=prediction.objects.float())
    ids = objects_distribution.sample()
    objects = F.one_hot(ids, prediction.objects.shape[-1]).float()
    active = (ids != 0).float()
    attrs_distribution = torch.distributions.Bernoulli(logits=prediction.attributes.float())
    raw_attrs = attrs_distribution.sample()
    edge_distribution = torch.distributions.Bernoulli(logits=prediction.relations.float())
    raw_edges = edge_distribution.sample()
    valid_edges = active[:, :, None] * active[:, None, :]
    valid_edges = valid_edges * (1 - torch.eye(active.shape[1], device=active.device))[None]
    attrs = raw_attrs * active[..., None]
    edges = raw_edges * valid_edges[..., None]
    log_probability = objects_distribution.log_prob(ids).sum(-1)
    log_probability = log_probability + (attrs_distribution.log_prob(raw_attrs) * active[..., None]).sum((1, 2))
    log_probability = log_probability + (edge_distribution.log_prob(raw_edges) * valid_edges[..., None]).sum((1, 2, 3))
    return GraphBatch(objects, attrs, edges), log_probability


def reinforce_contrastive(image_prediction, text_prediction, encoder, groups, logit_scale, samples=4, negative_prediction=None, owners=None, negative_weight=1.0, margin=0.15):
    if samples < 2:
        raise ValueError("Leave-one-out REINFORCE requires at least two independent samples")
    losses, log_probabilities = [], []
    for _ in range(samples):
        image_graph, image_log_prob = sample_graph_policy(image_prediction)
        text_graph, text_log_prob = sample_graph_policy(text_prediction)
        image_embedding, text_embedding = encoder(image_graph), encoder(text_graph)
        loss = multipositive_infonce(image_embedding, text_embedding, groups, logit_scale)
        joint_log_probability = (image_log_prob + text_log_prob).sum()
        if negative_prediction is not None:
            negative_graph, negative_log_prob = sample_graph_policy(negative_prediction)
            loss = loss + negative_weight * counterfactual_margin(image_embedding, text_embedding, encoder(negative_graph), owners, margin)
            joint_log_probability = joint_log_probability + negative_log_prob.sum()
        losses.append(loss)
        log_probabilities.append(joint_log_probability)
    costs = torch.stack(losses)
    detached = costs.detach()
    baseline = (detached.sum() - detached) / (samples - 1)
    policy = ((detached - baseline) * torch.stack(log_probabilities)).mean()
    return costs.mean() + policy, float(costs.detach().mean())

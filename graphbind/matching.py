from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import Tensor
import torch.nn.functional as F
from .parser import GraphPrediction
from .schema import SceneGraph, Vocabulary


@dataclass
class Assignment:
    predicted: Tensor
    target: Tensor


def box_giou(first: Tensor, second: Tensor) -> Tensor:
    area_first = (first[..., 2:] - first[..., :2]).clamp_min(0).prod(-1)
    area_second = (second[..., 2:] - second[..., :2]).clamp_min(0).prod(-1)
    lower = torch.maximum(first[..., :2], second[..., :2])
    upper = torch.minimum(first[..., 2:], second[..., 2:])
    intersection = (upper - lower).clamp_min(0).prod(-1)
    union = area_first + area_second - intersection
    enclosure_lower = torch.minimum(first[..., :2], second[..., :2])
    enclosure_upper = torch.maximum(first[..., 2:], second[..., 2:])
    enclosure = (enclosure_upper - enclosure_lower).clamp_min(0).prod(-1)
    return intersection / union.clamp_min(1e-7) - (enclosure - union) / enclosure.clamp_min(1e-7)


@torch.no_grad()
def match_graph(prediction: GraphPrediction, batch_index: int, graph: SceneGraph, vocabulary: Vocabulary, use_boxes: bool, refinement_steps: int = 2, cost_mode: str = 'legacy') -> Assignment:
    if cost_mode not in {'legacy', 'detr'}:
        raise ValueError('Matching cost must be legacy or detr')
    logits = prediction.objects[batch_index].float()
    k, n = logits.shape[0], len(graph.nodes)
    device = logits.device
    if n > k:
        raise ValueError("More target nodes than parser slots")
    if not n:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return Assignment(empty, empty)
    labels = torch.tensor([vocabulary.object_id(node.label) for node in graph.nodes], device=device)
    unary = -logits.log_softmax(-1)[:, labels] if cost_mode == 'legacy' else -logits.softmax(-1)[:, labels]
    for t, node in enumerate(graph.nodes):
        for attr in node.attributes if cost_mode == 'legacy' else []:
            unary[:, t] += 0.2 * F.softplus(-prediction.attributes[batch_index, :, vocabulary.attribute_id(attr)].float())
        for attr in node.absent_attributes if cost_mode == 'legacy' else []:
            unary[:, t] += 0.2 * F.softplus(prediction.attributes[batch_index, :, vocabulary.attribute_id(attr)].float())
        if use_boxes and node.box is not None:
            box = torch.tensor(node.box, device=device, dtype=torch.float32)
            pred_boxes = prediction.boxes[batch_index].float()
            if cost_mode == 'detr':
                predicted_center_size = torch.cat([(pred_boxes[:, :2] + pred_boxes[:, 2:]) / 2, pred_boxes[:, 2:] - pred_boxes[:, :2]], -1)
                target_center_size = torch.cat([(box[:2] + box[2:]) / 2, box[2:] - box[:2]])
                unary[:, t] += 5 * (predicted_center_size - target_center_size).abs().sum(-1) + 2 * (1 - box_giou(pred_boxes, box))
            else:
                unary[:, t] += 2 * (pred_boxes - box).abs().sum(-1) + (1 - box_giou(pred_boxes, box))
    row, col = linear_sum_assignment(unary.cpu().numpy())
    ids = {node.id: t for t, node in enumerate(graph.nodes)}
    for _ in range(refinement_steps):
        target_to_slot = {int(t): int(p) for p, t in zip(row, col)}
        relational = torch.zeros_like(unary)
        counts = torch.zeros(n, device=device)
        for edge in graph.edges:
            if edge.status == "uncertain":
                continue
            s, o = ids[edge.source], ids[edge.target]
            p = vocabulary.predicate_id(edge.predicate)
            sign = -1 if edge.status == "present" else 1
            r = prediction.relations[batch_index]
            relational[:, s] += F.softplus(sign * r[:, target_to_slot[o], p].float())
            relational[:, o] += F.softplus(sign * r[target_to_slot[s], :, p].float())
            counts[s] += 1
            counts[o] += 1
        cost = unary + 0.3 * relational / counts.clamp_min(1)[None]
        row, col = linear_sum_assignment(cost.cpu().numpy())
    return Assignment(torch.as_tensor(np.asarray(row).copy(), device=device), torch.as_tensor(np.asarray(col).copy(), device=device))

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import Tensor
import torch.nn.functional as F
from .matching import Assignment, match_graph
from .parser import GraphParser, GraphPrediction
from .schema import SceneGraph, Vocabulary


@torch.no_grad()
def partial_assignment(parser: GraphParser, h: Tensor, boxes: Tensor, objects: Tensor, attributes: Tensor,
                       graph: SceneGraph, vocabulary: Vocabulary, cost_mode: str = 'legacy',
                       chunk_rows: int = 16, refinement_steps: int = 2, relation_weight: float = 1.) -> Assignment:
    if cost_mode != 'symbolic':
        return match_graph(GraphPrediction(objects, attributes, h.new_empty(0), boxes), 0, graph,
            vocabulary, True, 0, cost_mode)
    if refinement_steps < 0 or relation_weight < 0 or chunk_rows < 1:
        raise ValueError('Symbolic matching requires nonnegative refinement/weight and positive chunks')
    n, slots = len(graph.nodes), h.shape[1]
    if n > slots:
        raise ValueError('Graph exceeds parser capacity; refusing symbolic target truncation')
    if not n:
        empty = torch.empty(0, device=h.device, dtype=torch.long)
        return Assignment(empty, empty)
    labels = torch.tensor([vocabulary.object_id(node.label) for node in graph.nodes], device=h.device)
    unary = -objects[0].float().log_softmax(-1)[:, labels]
    for t, node in enumerate(graph.nodes):
        facts = [(a, -1.) for a in node.attributes] + [(a, 1.) for a in node.absent_attributes]
        for attribute, sign in facts:
            unary[:, t] += .2 / len(facts) * F.softplus(sign * attributes[0, :, vocabulary.attribute_id(attribute)].float())
    unary_cpu = unary.cpu().numpy()
    row, col = linear_sum_assignment(unary_cpu)
    edges = [edge for edge in graph.edges if edge.status != 'uncertain']
    if not edges or not refinement_steps or relation_weight == 0:
        return Assignment(torch.as_tensor(row.copy(), device=h.device), torch.as_tensor(col.copy(), device=h.device))
    names = sorted({edge.predicate for edge in edges})
    indices = torch.tensor([vocabulary.predicate_id(p) for p in names], device=h.device)
    relations = torch.cat([parser.relation_rows(h, boxes, start, min(slots, start + chunk_rows), True, indices)
        for start in range(0, slots, chunk_rows)], dim=1)[0].float().cpu().numpy()
    ids, predicates = {node.id: i for i, node in enumerate(graph.nodes)}, {p: i for i, p in enumerate(names)}
    known = [(ids[e.source], ids[e.target], predicates[e.predicate], -1. if e.status == 'present' else 1.) for e in edges]
    def objective(rows, cols):
        assignment = dict(zip(cols, rows))
        relation = sum(np.logaddexp(0., sign * relations[assignment[s], assignment[o], p]) for s, o, p, sign in known) / len(known)
        return float(unary_cpu[rows, cols].mean() + relation_weight * relation)
    best_row, best_col, best = row.copy(), col.copy(), objective(row, col)
    for _ in range(refinement_steps):
        assigned = dict(zip(col, row))
        relational, counts = np.zeros_like(unary_cpu), np.zeros(n)
        for s, o, p, sign in known:
            relational[:, s] += np.logaddexp(0., sign * relations[:, assigned[o], p])
            relational[:, o] += np.logaddexp(0., sign * relations[assigned[s], :, p])
            counts[s] += 1
            counts[o] += 1
        row, col = linear_sum_assignment(unary_cpu + relation_weight * relational / counts.clip(1)[None])
        value = objective(row, col)
        if value < best:
            best_row, best_col, best = row.copy(), col.copy(), value
    return Assignment(torch.as_tensor(best_row, device=h.device), torch.as_tensor(best_col, device=h.device))

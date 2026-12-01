from collections import Counter, defaultdict
from itertools import combinations, permutations, product
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from .schema import SceneGraph

SPATIAL_PREDICATES = frozenset({'to the left of', 'to the right of', 'left of', 'right of',
    'above', 'below', 'behind', 'in front of', 'inside', 'contain', 'under', 'underneath'})
DIRECTIONAL_PREDICATES = SPATIAL_PREDICATES - {'inside', 'contain'}
DIRECTIONAL_INVERSE = {'to the left of': 'to the right of', 'to the right of': 'to the left of',
    'left of': 'right of', 'right of': 'left of', 'above': 'below', 'below': 'above',
    'in front of': 'behind', 'behind': 'in front of'}


def symbolic_alignment(prediction: SceneGraph, target: SceneGraph, exact_limit: int = 20000,
                       restarts: int = 4, refinement_steps: int = 6) -> dict:
    if exact_limit < 1 or restarts < 1 or refinement_steps < 0:
        raise ValueError('Symbolic alignment search budgets must be positive')
    pred_ids = {n.id: i for i, n in enumerate(prediction.nodes)}
    true_ids = {n.id: i for i, n in enumerate(target.nodes)}
    pred_edges = {(pred_ids[e.source], pred_ids[e.target], e.predicate)
        for e in prediction.edges if e.status == 'present'}
    true_edges = [(true_ids[e.source], true_ids[e.target], e.predicate)
        for e in target.edges if e.status == 'present']
    attrs = [set(n.attributes) for n in prediction.nodes]
    true_attrs = [set(n.attributes) for n in target.nodes]
    groups = []
    for label in sorted({n.label for n in target.nodes}):
        ts = [i for i, n in enumerate(target.nodes) if n.label == label]
        ps = [i for i, n in enumerate(prediction.nodes) if n.label == label]
        groups.append((ts, ps))
    def score(mapping):
        attributes = sum(len(true_attrs[t] & attrs[p]) for t, p in enumerate(mapping) if p >= 0)
        edges = sum((mapping[s], mapping[o], p) in pred_edges for s, o, p in true_edges
            if mapping[s] >= 0 and mapping[o] >= 0)
        return attributes + edges
    def options(ts, ps):
        if len(ts) <= len(ps):
            for values in permutations(ps, len(ts)):
                yield list(zip(ts, values))
        else:
            for chosen in combinations(ts, len(ps)):
                for values in permutations(ps):
                    yield list(zip(chosen, values))
    search_size = 1
    for ts, ps in groups:
        search_size *= math.perm(max(len(ts), len(ps)), min(len(ts), len(ps)))
        if search_size > exact_limit:
            break
    best, best_score = [-1] * len(target.nodes), -1
    if search_size <= exact_limit:
        for choices in product(*(list(options(ts, ps)) for ts, ps in groups)):
            mapping = [-1] * len(target.nodes)
            for pairs in choices:
                for t, p in pairs:
                    mapping[t] = p
            value = score(mapping)
            if value > best_score:
                best, best_score = mapping, value
        exact = True
    else:
        incidents = defaultdict(list)
        pred_signature, true_signature = [Counter() for _ in prediction.nodes], [Counter() for _ in target.nodes]
        for s, o, p in pred_edges:
            pred_signature[s][('out', p, prediction.nodes[o].label)] += 1
            pred_signature[o][('in', p, prediction.nodes[s].label)] += 1
        for s, o, p in true_edges:
            true_signature[s][('out', p, target.nodes[o].label)] += 1
            true_signature[o][('in', p, target.nodes[s].label)] += 1
            incidents[s].append((o, p, True))
            incidents[o].append((s, p, False))
        rng = np.random.default_rng(20261103)
        for restart in range(restarts):
            mapping = [-1] * len(target.nodes)
            for ts, ps in groups:
                if not ps:
                    continue
                cost = np.array([[len(true_attrs[t] & attrs[p]) + sum((true_signature[t] & pred_signature[p]).values())
                    for p in ps] for t in ts], dtype=float)
                if restart:
                    cost = rng.random(cost.shape)
                rows, cols = linear_sum_assignment(-cost)
                for i, j in zip(rows, cols):
                    mapping[ts[i]] = ps[j]
            for step in range(refinement_steps + 1):
                value = score(mapping)
                if value > best_score:
                    best, best_score = mapping.copy(), value
                if step == refinement_steps:
                    break
                updated = mapping.copy()
                for ts, ps in groups:
                    if not ps:
                        continue
                    cost = np.array([[len(true_attrs[t] & attrs[p]) + sum(
                        ((p, mapping[neighbor], predicate) if outgoing else (mapping[neighbor], p, predicate)) in pred_edges
                        for neighbor, predicate, outgoing in incidents[t] if mapping[neighbor] >= 0)
                        for p in ps] for t in ts], dtype=float)
                    rows, cols = linear_sum_assignment(-cost)
                    for t in ts:
                        updated[t] = -1
                    for i, j in zip(rows, cols):
                        updated[ts[i]] = ps[j]
                if updated == mapping:
                    break
                mapping = updated
        exact = False
    matched = [(s, o, p) for s, o, p in true_edges
        if best[s] >= 0 and best[o] >= 0 and (best[s], best[o], p) in pred_edges]
    spatial = [e for e in true_edges if e[2] in SPATIAL_PREDICATES]
    direction = [e for e in true_edges if e[2] in DIRECTIONAL_PREDICATES]
    direction_only = sum(e in matched and (best[e[1]], best[e[0]], e[2]) not in pred_edges
        and (best[e[0]], best[e[1]], DIRECTIONAL_INVERSE.get(e[2], '')) not in pred_edges for e in direction)
    counts = {'supplied_nodes': len(target.nodes), 'predicted_nodes': len(prediction.nodes),
        'matched_label_nodes': sum(p >= 0 for p in best),
        'supplied_attributes': sum(len(a) for a in true_attrs),
        'matched_attributes': sum(len(true_attrs[t] & attrs[p]) for t, p in enumerate(best) if p >= 0),
        'supplied_edges': len(true_edges), 'predicted_edges': len(pred_edges), 'matched_edges': len(matched),
        'supplied_spatial_edges': len(spatial), 'matched_spatial_edges': sum(e in matched for e in spatial),
        'supplied_directional_edges': len(direction), 'matched_directional_edges_without_reverse': direction_only}
    if exact:
        max_attrs = sum(len(a) for a in true_attrs)
        upper = min(len(true_edges), best_score)
    else:
        max_attrs = sum(len(a) for a in true_attrs)
        labels = {n.label for n in prediction.nodes}
        predicates = {e[2] for e in pred_edges}
        upper = sum(target.nodes[s].label in labels and target.nodes[o].label in labels
            and predicate in predicates for s, o, predicate in true_edges)
    return {'counts': counts, 'target_to_prediction': {target.nodes[t].id: prediction.nodes[p].id for t, p in enumerate(best) if p >= 0},
        'alignment_exact': exact, 'alignment_objective': 'maximize supplied positive attribute and directed-edge overlap, under maximum label-compatible injective node coverage',
        'matched_positive_attribute_edge_score': best_score,
        'edge_overlap_upper_bound': min(len(true_edges), upper),
        'supplied_attribute_upper_bound': max_attrs,
        'scope': 'No boxes or instance IDs in the alignment objective. One global injective mapping per graph; exact enumeration when affordable, otherwise a reported approximate lower bound. Missing annotations do not define precision or absent labels.'}

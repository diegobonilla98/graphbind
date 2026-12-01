"""Test explicit qualitative spatial relations as an instance identity ablation."""
from collections import defaultdict
from itertools import combinations
import json

from experiments.audit_relational_identity import measure
from experiments.prepare_natural_relational_readiness import DESTINATION
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.schema import Edge, SceneGraph

MINIMUM_GAP = .02
CENTER_GAP = .12
CANONICAL_POSITIVE = {'left of': {'left of', 'to left of', 'to the left of'},
                      'above': {'above', 'over'}}
INVERSES = {'left of': {'right of', 'to right of', 'to the right of'}, 'above': {'below', 'under'}}


def sparse_order_edges(nodes: list, edges: list[Edge], position) -> list[Edge]:
    """Keep an edge only if earlier successors cannot already reach its endpoint."""
    ordered = sorted(nodes, key=position)
    pending = {(edge.source,edge.target): edge for edge in edges}
    reach = {}
    retained = []
    for node in reversed(ordered):
        reachable = set()
        for successor in ordered:
            edge = pending.get((node.id,successor.id))
            if edge is not None and successor.id not in reachable:
                retained.append(edge)
                reachable.add(successor.id)
                reachable.update(reach[successor.id])
        reach[node.id] = reachable
    return retained


def with_order_edges(graph: SceneGraph, sparse: bool = False, centers: bool = False) -> SceneGraph:
    """Add typed image-plane order facts under an explicit spatial annotation rule."""
    labels = defaultdict(list)
    for node in graph.nodes:
        if node.box is not None:
            labels[node.label].append(node)
    existing = defaultdict(set)
    for edge in graph.edges:
        existing[edge.source, edge.target].add((edge.predicate, edge.status))
    additions = []
    for nodes in labels.values():
        for axis, predicate in enumerate(('left of', 'above')):
            def position(node):
                start, end = node.box[axis], node.box[axis+2]
                return (start+end)*.5 if centers else start

            candidates = []
            for a, b in combinations(nodes, 2):
                first, second = sorted((a,b), key=position)
                gap = (position(second)-position(first) if centers
                       else second.box[axis]-first.box[axis+2])
                minimum = CENTER_GAP if centers else MINIMUM_GAP
                if gap <= minimum:
                    continue
                forward = existing[first.id,second.id]
                backward = existing[second.id,first.id]
                if any(p in CANONICAL_POSITIVE[predicate] for p,_ in forward):
                    continue
                if any(p in INVERSES[predicate] and status == 'present' for p,status in forward):
                    continue
                if any((p in CANONICAL_POSITIVE[predicate] and status == 'present')
                        or (p in INVERSES[predicate] and status == 'absent') for p,status in backward):
                    continue
                candidates.append(Edge(source=first.id, target=second.id, predicate=predicate))
            additions.extend(sparse_order_edges(nodes, candidates, position) if sparse else candidates)
    # Keep completeness flags and every original annotation.
    return SceneGraph.model_validate(graph.model_dump() | {'edges': [*graph.edges,*additions]})


def versioned_view(rows, sparse, centers):
    modified = []
    for row in rows:
        original = SceneGraph.model_validate(row['graph'])
        augmented = with_order_edges(original, sparse, centers)
        # Verify the new information is entirely in relations.
        if canonical_graph_json(original,False) != canonical_graph_json(augmented,False):
            raise ValueError('The qualitative order ablation changed the attributed inventory')
        modified.append(row | {'graph': augmented.model_dump()})
    return modified


def run(sparse=False, centers=False):
    original = json.loads((DESTINATION/'manifest.json').read_text())
    results, views = {}, {}
    for split in ('train','development'):
        rows = original[split]
        augmented = versioned_view(rows, sparse, centers)
        before, after = measure(rows), measure(augmented)
        views[split] = augmented
        results[split] = dict(before=before['counts'], after=after['counts'],
                              added_positive_edges=sum(len(b['graph']['edges'])-len(a['graph']['edges'])
                                                       for a,b in zip(rows,augmented)))
    order_rule = ('same-category box centers separated along the axis' if centers
                  else 'disjoint same-category boxes along the axis')
    scope = (f'Explicit ablation using normalized source boxes to infer positive left-of and above relations for '
             f'{order_rule}. Only typed edges can cross the bottleneck. The supplied partial graph, source '
             'provenance and all established splits are preserved.')
    suffix = ('_centers' if centers else '') + ('_sparse' if sparse else '')
    minimum_gap = CENTER_GAP if centers else MINIMUM_GAP
    if sparse:
        scope += ' The transitive reduction of inferred edges retains their image-plane order reachability.'
    atomic_json(DESTINATION/f'qualitative_order{suffix}_view.json', dict(scope=scope, minimum_gap=minimum_gap, **views))
    atomic_json(DESTINATION/f'qualitative_order{suffix}_audit.json', dict(scope=scope, minimum_gap=minimum_gap, **results))
    return results


if __name__ == '__main__':
    print(json.dumps(run(sparse=True),indent=2))

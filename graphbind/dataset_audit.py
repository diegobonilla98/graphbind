from collections import Counter
from .discovery import DiscoveredRegion
from .graph_completion import CompletedGraph, validate_coverage


def audit_record(record: dict) -> dict:
    graph = CompletedGraph.model_validate(record["annotation"])
    regions = [DiscoveredRegion.model_validate(r) for r in record["regions"]]
    validate_coverage(graph, regions)
    if graph.symbols_only() != record["graph"]:
        raise ValueError("Symbolic graph contains metadata or differs from annotation")
    nodes = {n.id:n for n in graph.nodes}
    triples = {(e.source,e.target,e.predicate) for e in graph.edges}
    conflicts = []
    asymmetric = {"left of", "right of", "above", "below", "in", "contains", "part of", "behind", "in front of"}
    for s,t,p in triples:
        if p in asymmetric and (t,s,p) in triples and s<t:
            conflicts.append({"type":"reversed_asymmetric_claims","edges":[[s,t,p],[t,s,p]]})
    for first,second in [("left of","right of"),("above","below"),("in front of","behind"),("in","contains")]:
        for s,t,p in triples:
            if p==first and (s,t,second) in triples:
                conflicts.append({"type":"opposing_predicates","edges":[[s,t,first],[s,t,second]]})
    adjacency = {i:[] for i in nodes}
    for s,t,p in triples:
        if p=="part of": adjacency[s].append(t)
    visited, active = set(), set()
    def visit(node):
        if node in active:return True
        if node in visited:return False
        active.add(node)
        for target in adjacency[node]:
            if visit(target):return True
        active.remove(node);visited.add(node)
        return False
    if any(visit(node) for node in nodes if node not in visited):
        conflicts.append({"type":"part_of_cycle"})
    owners = {}
    instances = record.get("visual_review",{}).get("corrections",{}).get("instances",[])
    roots = {i["canonical_id"] for i in instances}
    for instance in instances:
        for part in instance["part_node_ids"]:
            owners.setdefault(part,set()).add(instance["canonical_id"])
    for s,t,p in triples:
        if p=="part of" and s in owners and t in roots and t not in owners[s]:
            expected=owners[s]
            if all(nodes[t].label==nodes[parent].label for parent in expected):
                conflicts.append({"type":"part_assigned_to_other_instance","edge":[s,t,p],"expected_owners":sorted(expected)})
    return {"regions":len(regions),"nodes":len(nodes),"edges":len(triples),"canonical_anchors":sum(n.id.startswith('a_') for n in graph.nodes),
        "unidentified":sum(n.label=="unknow" for n in graph.nodes),"identity_groups":len(instances),
        "labels":dict(Counter(n.label for n in graph.nodes)),"conflicts":conflicts,
        "coverage_preserved":True,"symbolic_boundary_preserved":True}

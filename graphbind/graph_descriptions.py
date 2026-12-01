from collections import Counter
import json
from .schema import SceneGraph


def object_description(label: str, attributes: list[str]) -> str:
    return json.dumps({'object': label, 'visible_attributes': sorted(set(attributes))}, sort_keys=True)


def graph_descriptions(graph: SceneGraph, mode: str = 'neighborhoods') -> list[str]:
    graph = graph.symbols_only()
    if not graph.nodes:
        raise ValueError('Graph reconstruction requires a nonempty observed semantic scope')
    descriptions = {n.id: object_description(n.label, n.attributes) for n in graph.nodes}
    if mode in {'objects', 'facts'}:
        facts = ['Object occurrence: ' + descriptions[n.id] for n in graph.nodes]
        if mode == 'facts':
            facts.extend('Directed relation: ' + json.dumps([descriptions[e.source], e.predicate, descriptions[e.target]])
                for e in graph.edges)
        return sorted(facts)
    if mode != 'neighborhoods':
        raise ValueError('Graph description mode must be neighborhoods, facts or objects; coarse modes are explicit ablations')
    incoming = {n.id: [] for n in graph.nodes}
    outgoing = {n.id: [] for n in graph.nodes}
    for edge in graph.edges:
        outgoing[edge.source].append([edge.predicate, descriptions[edge.target]])
        incoming[edge.target].append([edge.predicate, descriptions[edge.source]])
    contexts = []
    for node in graph.nodes:
        contexts.append(json.dumps({'this_object': descriptions[node.id],
            'relations_from_this_same_object': sorted(outgoing[node.id]),
            'relations_to_this_same_object': sorted(incoming[node.id])}, sort_keys=True))
    return sorted(contexts)


def description_inventory(graph: SceneGraph, mode: str) -> dict[str, int]:
    return dict(sorted(Counter(graph_descriptions(graph, mode)).items()))

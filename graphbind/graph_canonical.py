import json
from .schema import Edge, Node, SceneGraph


def canonical_graph(graph: SceneGraph, include_edges: bool = True) -> SceneGraph:
    """Exact colored-graph canonization; references encode topology, never original IDs."""
    import igraph
    symbols = graph.symbols_only()
    if not symbols.nodes:
        return SceneGraph(nodes=[])
    colors = [('object', node.label, tuple(sorted(set(node.attributes)))) for node in symbols.nodes]
    positions = {node.id: i for i, node in enumerate(symbols.nodes)}
    links: list[tuple[int, int]] = []
    if include_edges:
        for edge in symbols.edges:
            relation = len(colors)
            colors.extend([('predicate', edge.predicate), ('source_port',), ('target_port',)])
            links.extend([(positions[edge.source], relation + 1), (relation + 1, relation),
                          (relation, relation + 2), (relation + 2, positions[edge.target])])
    encoded_colors = [json.dumps(color, ensure_ascii=False, separators=(',', ':')) for color in colors]
    palette = {value: i for i, value in enumerate(sorted(set(encoded_colors)))}
    auxiliary = igraph.Graph(n=len(colors), edges=links, directed=False)
    auxiliary.vs['original_index'] = list(range(len(colors)))
    permutation = auxiliary.canonical_permutation(color=[palette[value] for value in encoded_colors])
    ordered = [index for index in auxiliary.permute_vertices(permutation).vs['original_index']
               if index < len(symbols.nodes)]
    mapping = {symbols.nodes[index].id: f'n{i}' for i, index in enumerate(ordered)}
    nodes = [Node(id=mapping[symbols.nodes[i].id], label=symbols.nodes[i].label,
                  attributes=sorted(set(symbols.nodes[i].attributes))) for i in ordered]
    edges = [Edge(source=mapping[e.source], target=mapping[e.target], predicate=e.predicate)
             for e in symbols.edges] if include_edges else []
    edges.sort(key=lambda e: (int(e.source[1:]), e.predicate, int(e.target[1:])))
    return SceneGraph(nodes=nodes, edges=edges)


def graph_wire(graph: SceneGraph, include_edges: bool = True) -> dict:
    canonical = canonical_graph(graph, include_edges)
    return {'nodes': [{'id': n.id, 'label': n.label, 'attributes': n.attributes} for n in canonical.nodes],
            'edges': [{'source': e.source, 'predicate': e.predicate, 'target': e.target} for e in canonical.edges]}


def canonical_graph_json(graph: SceneGraph, include_edges: bool = True) -> str:
    return json.dumps(graph_wire(graph, include_edges), ensure_ascii=False, separators=(',', ':'))

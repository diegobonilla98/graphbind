"""An indexed JSON wire format for complete discrete graphs."""
import json

from .graph_canonical import graph_wire
from .schema import Edge, Node, SceneGraph


INDEXED_GRAPH_PROMPT = (
    'Describe the visible scene as a directed relational graph. Return only JSON '
    '{"n":[["label",["attribute"]]],"e":[[0,"predicate",1]]}. '
    'Each entry in n is one physical individual with its label and a list of visible attributes. '
    'Indices are zero-based positions in n. Each entry in e is [source index, predicate, target index]. '
    'Both endpoints must refer to distinct existing nodes. For example '
    '{"n":[["person",["red"]],["cup",[]]],"e":[[0,"holding",1]]}. '
    'Use separate nodes for distinct individuals even when labels match. Keep isolated nodes. '
    'Include supported spatial, action and ownership relations. Multiple predicates per pair are allowed. '
    'Use unknow for unidentified objects. Omit uncertain facts, boxes and scores. Stop after the complete JSON.'
)


def indexed_graph_json(graph: SceneGraph) -> str:
    wire = graph_wire(graph)
    indices = {node['id']: index for index, node in enumerate(wire['nodes'])}
    nodes = [[node['label'], node['attributes']] for node in wire['nodes']]
    edges = [[indices[edge['source']], edge['predicate'], indices[edge['target']]] for edge in wire['edges']]
    return json.dumps({'n': nodes, 'e': edges}, ensure_ascii=False, separators=(',', ':'))


class IndexedGraphFormat:
    """Constrain item types during generation and validate positions and references afterward."""

    def __init__(self, object_schema: dict):
        node = object_schema['properties']['nodes']['items']['properties']
        edge = object_schema['properties']['edges']['items']['properties']
        self.labels = frozenset(node['label']['enum'])
        self.attributes = frozenset(node['attributes']['items']['enum'])
        self.predicates = frozenset(edge['predicate']['enum'])
        # The current prefix enforcer accepts homogeneous item unions, but does not
        # implement positional prefixItems. The parser below checks the exact tuple contract.
        node_row = {
            'type': 'array', 'minItems': 2, 'maxItems': 2,
            'items': {'anyOf': [node['label'], node['attributes']]},
        }
        edge_row = {
            'type': 'array', 'minItems': 3, 'maxItems': 3,
            'items': {'anyOf': [{'type': 'integer'}, edge['predicate']]},
        }
        self.schema = {
            'type': 'object', 'required': ['n', 'e'], 'additionalProperties': False,
            'properties': {'n': {'type': 'array', 'items': node_row}, 'e': {'type': 'array', 'items': edge_row}},
        }

    def parse(self, text: str) -> SceneGraph:
        payload = json.loads(text)
        if not isinstance(payload, dict) or set(payload) != {'n', 'e'}:
            raise ValueError('Indexed graph requires exactly n and e')
        if not isinstance(payload['n'], list) or not isinstance(payload['e'], list):
            raise ValueError('Indexed nodes and edges must be arrays')
        nodes = []
        for index, row in enumerate(payload['n']):
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError('Indexed node must be [label, [attributes]]')
            label, attributes = row
            if (not isinstance(label, str) or label not in self.labels
                    or not isinstance(attributes, list)
                    or any(not isinstance(attr, str) or attr not in self.attributes for attr in attributes)):
                raise ValueError('Indexed node has an invalid label or attributes')
            nodes.append(Node(id=f'n{index}', label=label, attributes=attributes))
        edges = []
        for row in payload['e']:
            if not isinstance(row, list) or len(row) != 3:
                raise ValueError('Indexed edge must be [source, predicate, target]')
            source, predicate, target = row
            if (type(source) is not int or type(target) is not int
                    or not 0 <= source < len(nodes) or not 0 <= target < len(nodes)
                    or not isinstance(predicate, str) or predicate not in self.predicates):
                raise ValueError('Indexed edge has invalid endpoints or predicate')
            edges.append(Edge(source=f'n{source}', target=f'n{target}', predicate=predicate))
        return SceneGraph(nodes=nodes, edges=edges).symbols_only()

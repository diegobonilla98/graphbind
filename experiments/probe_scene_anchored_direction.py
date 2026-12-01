"""Test whether explicit, coarse scene-location edges improve natural spatial readout."""
import json

import torch

from experiments.calibrate_relational_target import OUTPUT
from experiments.prepare_natural_direction_pairs import DESTINATION as PAIRS, make_manifest
from experiments.probe_natural_spatial_column_readout import run
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.schema import Edge, Node, SceneGraph

LOCATIONS = ('left third of image','middle third of image','right third of image')
CENTERS = (-2/3,0.,2/3)
PREDICATE = 'located in'
DESTINATION = PAIRS/'scene_anchor_column_readout'


def add_location_edges(graph: SceneGraph, annotated: SceneGraph, reflected: bool) -> SceneGraph:
    """Compile a categorical positive edge from each available source box centre."""
    bins = {n.id:min(2,int(3*(n.box[0]+n.box[2])/2)) for n in annotated.nodes if n.box is not None}
    if set(bins)-{n.id for n in graph.nodes}:
        raise ValueError('Anchor annotations refer to different physical nodes')
    anchors = [Node(id=f'image_region_{i}',label=label) for i,label in enumerate(LOCATIONS)]
    if set(LOCATIONS) & {n.label for n in graph.nodes}:
        raise ValueError('Source graph contains a reserved anchor category')
    edges = [Edge(source=n.id,target=anchors[2-bins[n.id] if reflected else bins[n.id]].id,predicate=PREDICATE)
             for n in graph.nodes if n.id in bins]
    return SceneGraph(nodes=[*graph.symbols_only().nodes,*anchors],edges=[*graph.symbols_only().edges,*edges])


def explicit_scene_anchors(graph: SceneGraph) -> dict[str,float]:
    positions = {n.id:CENTERS[LOCATIONS.index(n.label)] for n in graph.nodes if n.label in LOCATIONS}
    result = {}
    for edge in graph.edges:
        if edge.status == 'present' and edge.predicate == PREDICATE and edge.target in positions:
            if edge.source in result:
                raise ValueError('Physical node has multiple horizontal anchor edges')
            result[edge.source] = positions[edge.target]
    return result


def anchored_manifest() -> dict:
    cohort = json.loads((OUTPUT/'gqa_readiness_cohort'/'manifest.json').read_text())
    rows = {r['id']:SceneGraph.model_validate(r['graph']) for split in ('train','development') for r in cohort[split]}
    manifest = make_manifest()
    result = {}
    for split,pairs in manifest['splits'].items():
        result[split] = []
        for pair in pairs:
            src = rows[pair['source_record']]
            augmented = {name:row | {'graph':add_location_edges(SceneGraph.model_validate(row['graph']),src,name=='mirrored').model_dump()}
                         for name,row in ((name,pair[name]) for name in ('original','mirrored'))}
            a,b = (SceneGraph.model_validate(augmented[name]['graph']) for name in ('original','mirrored'))
            if canonical_graph_json(a,False)!=canonical_graph_json(b,False):
                raise ValueError('Location attachments changed the matched inventory')
            if explicit_scene_anchors(b)!={key:-value for key,value in explicit_scene_anchors(a).items()}:
                raise ValueError('Location attachments do not invert under reflection')
            result[split].append(pair | augmented)
    return {'splits': result, 'scope':'Positive symbolic location edges computed from external box centres for this supplied-graph diagnostic. '
                                   'The decoder receives only the categorical relation and scene region labels. The targets and image families '
                                   'are identical to the original mirror probe.'}


if __name__=='__main__':
    torch.set_num_threads(8)
    manifest = anchored_manifest()
    atomic_json(PAIRS/'scene_anchor_manifest.json',manifest)
    result = run(destination=DESTINATION,manifest=manifest,ranker=explicit_scene_anchors)
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','training_families','development_families')},indent=2))

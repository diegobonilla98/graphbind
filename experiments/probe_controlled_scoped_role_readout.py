"""Check the fixed-site and full-target readouts on known controlled role changes."""
import json
import time

import torch

from experiments.prepare_relational_compositions import DESTINATION as SOURCE, make_manifest
from experiments.prepare_scoped_role_readout import DESTINATION, LOCATION, REGIONS, ROLES
from experiments.probe_scoped_role_readout import descriptors, measure, normalized_targets, scoped_kernels
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.schema import Edge, Node, SceneGraph


def graph_view(row: dict) -> SceneGraph:
    graph = SceneGraph.model_validate(row['graph']).symbols_only()
    lateral = next(e for e in graph.edges if e.predicate=='left of')
    anchors = [Node(id=f'fixed_region_{i}',label=REGIONS[i]) for i in (3,5)]
    return SceneGraph(nodes=[*graph.nodes,*anchors],
                      edges=[e for e in graph.edges if e.predicate in ROLES]+[
                          Edge(source=node,target=anchor.id,predicate=LOCATION)
                          for node,anchor in zip((lateral.source,lateral.target),anchors)])


def run() -> dict:
    path = DESTINATION/'controlled_result.json'
    if path.exists():
        raise FileExistsError(f'Retain the completed diagnostic at {path}')
    started = time.monotonic()
    splits = make_manifest()['splits']
    train, dev = splits['train'],splits['unseen_codes']
    rows = train+dev
    graphs = [graph_view(r) for r in rows]
    family_graphs = {(r['source_group'],r['variant']):g for r,g in zip(dev,graphs[len(train):])}
    foils = [family_graphs[r['source_group'],1-r['variant']] for r in dev]
    for correct,wrong in zip(graphs[len(train):],foils):
        if (descriptors(correct,'location')!=descriptors(wrong,'location')
                or canonical_graph_json(correct)==canonical_graph_json(wrong)):
            raise ValueError('The control must change the cup holder while fixing the inventory and person locations')
    kernels = scoped_kernels(graphs,foils,len(train))
    values, contract = normalized_targets(rows,len(train),SOURCE)
    results = {target:measure(data,rows,len(train),len(dev),kernels,
                              [{'predicate':'holding'} for _ in dev],list(range(len(dev))))
               for target,data in values.items()}
    result = {'targets':results,'contract':contract,'seconds':time.monotonic()-started,
              'train_renders':len(train),'unseen_composition_renders':len(dev),
              'scope':'Previously cached renderer with unseen graph compositions. Known alternative cup holder on the same '
                      'family. Location graph contains fixed person positions and omits item positions that would reveal the answer.'}
    atomic_json(path,result)
    return result


if __name__ == '__main__':
    torch.set_num_threads(5)
    result = run()
    print(json.dumps({target:{scope:{key:view[key] for key in ('fve','vs_location','role_accuracy')}
                              for scope,view in comparison['scopes'].items()}
                      for target,comparison in result['targets'].items()},indent=2))

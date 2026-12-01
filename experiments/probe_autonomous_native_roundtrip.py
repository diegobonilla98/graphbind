"""Measure the full native target after actual image-only scoped graph inference."""
import json
from pathlib import Path
import time

from PIL import Image
import torch

from experiments.calibrate_relational_target import OUTPUT,SEED,SOURCE
from experiments.probe_autonomous_role_graphs import DESTINATION as PARSER
from experiments.probe_difficult_visual_roles import DESTINATION as CHALLENGE
from experiments.probe_predicted_role_boxes import canonical_label
from experiments.probe_scoped_role_readout import normalized_targets
from experiments.probe_shared_tile_decoder import VIEW_NAMES,fit,graph_design,native_tiles
from experiments.probe_tile_sample_scaling import DESTINATION as TRAIN_COHORT
from experiments.prepare_scoped_role_readout import LOCATION,REGIONS,ROLES,scoped_graph
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'autonomous_native_roundtrip'
TRAIN_FAMILIES = 384


def same_scope(graph: SceneGraph) -> SceneGraph:
    """Keep the known positive person/item scope and its categorical anchor edges."""
    graph = graph.symbols_only()
    positives = [e for e in graph.edges if e.predicate in ROLES]
    keep = {n.id for n in graph.nodes if canonical_label(n.label)=='person'}
    keep.update(e.target for e in positives)
    keep.update(e.source for e in positives)
    locations = [e for e in graph.edges if e.predicate==LOCATION and e.source in keep]
    keep.update(e.target for e in locations)
    nodes = [n.model_copy(update={'label':n.label if n.label in REGIONS else canonical_label(n.label),
                                  'attributes':[]}) for n in graph.nodes if n.id in keep]
    return SceneGraph(nodes=nodes,edges=positives+locations)


def supplied(row):
    path = SOURCE/'pixels'/Path(row['image_path']).name
    with Image.open(path) as image:
        graph = scoped_graph(SceneGraph.model_validate(row['graph']),image.size)
    return same_scope(graph)


def graph_views(graphs,view):
    transformed = []
    for graph in graphs:
        readback = SceneGraph.model_validate_json(canonical_graph_json(graph))
        design = graph_design(graph,view)
        if not torch.equal(graph_design(readback,view),design):
            raise ValueError('Graph-only reconstruction changed under canonical JSON serialization')
        transformed.append(design)
    return torch.stack(transformed)


def summarize(cases,view_errors,baseline):
    result = {}
    for kind,views in view_errors.items():
        records = []
        for i,row in enumerate(cases):
            values = {name:items[i] for name,items in views.items()}
            records.append({'id':row['id'],'family':row['source_group'],'baseline':baseline[i],'by_view':values,
                            'bound_gain':values['unbound']-values['bound'],
                            'relation_gain':values['location']-values['bound']})
        denom = sum(baseline)
        result[kind] = {'fve':{name:1-sum(items)/denom for name,items in views.items()},
                        'contrasts':{name:family_interval(records,name,'baseline',SEED,10000)
                                     for name in ('bound_gain','relation_gain')},'records':records}
    return result


def run(parser_directory=PARSER,destination=DESTINATION):
    destination.mkdir(parents=True,exist_ok=False)
    chosen = json.loads((TRAIN_COHORT/'protocol.json').read_text())['train'][:TRAIN_FAMILIES]
    parser = json.loads((parser_directory/'result.json').read_text())['records']
    annotated_cases = {r['id']:r for r in json.loads((CHALLENGE/'protocol.json').read_text())['rows']}
    cases = [annotated_cases[record['id']] for record in parser]
    rows = chosen+cases
    for key in (lambda r:r['source_group'],lambda r:r['provenance']['image_sha256']):
        if len({key(row) for row in rows})!=len(rows):
            raise ValueError('Round-trip benchmark and fit must be disjoint by photo and family')
    train_size = len(chosen)
    train_graphs = [same_scope(SceneGraph.model_validate(r['graph'])) for r in chosen]
    gold_graphs = [supplied(r) for r in cases]
    predicted_graphs = [SceneGraph.model_validate(r['graph']) for r in parser]
    # Retain all generated item/person nodes, including isolated items that may lack an accepted relation.
    atomic_json(destination/'protocol.json',{'train_ids':[r['id'] for r in chosen],'case_ids':[r['id'] for r in cases],
        'parser_results':str(parser_directory/'result.json'),
        'scope':'Exact full four-level Qwen tensor reconstructed from strict published graph JSON. Fit uses '
                'registered scope-matched person/item positives and categorical locations, without raw boxes or attributes. '
                'All actual parser outcomes are scored, including graphs with no emitted relation. Raw source annotation is '
                'a separate supplied-view diagnostic. This never fits on the challenge panel.'})
    targets,contract = normalized_targets(rows,train_size)
    tiled = native_tiles(targets['all_native_levels'],NativeFeatureContract())
    train_target,held_target = tiled[:train_size],tiled[train_size:]
    errors = {'image_only_graph':{},'supplied_graph':{}}
    fit_stats = {}
    started = time.monotonic()
    for view in VIEW_NAMES:
        X = graph_views(train_graphs,view)
        model,alpha,cv = fit(X,train_target,[r['source_group'] for r in chosen])
        fit_stats[view] = {'alpha':alpha,'train_cv_tile_error':cv}
        for name,graph in (('image_only_graph',predicted_graphs),('supplied_graph',gold_graphs)):
            reconstruction = graph_views(graph,view)@model
            errors[name][view] = (reconstruction-held_target).square().mean((1,2)).tolist()
    baseline = held_target.square().mean((1,2)).tolist()
    result = {'roundtrip':summarize(cases,errors,baseline),'train_families':train_size,
              'case_count':len(cases),'native_contract':contract,'fits':fit_stats,'seconds':time.monotonic()-started}
    atomic_json(destination/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(10)
    result = run()
    print(json.dumps({k:{m:v[m] for m in ('fve','contrasts')} for k,v in result['roundtrip'].items()},indent=2))

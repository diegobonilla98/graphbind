"""Compare annotation sources with identical counts of one-edge holding and wearing graphs."""
from collections import Counter
import json

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_scoped_role_readout import interaction_edges, priority
from experiments.probe_cell_role_decoder import Panel, load_panels, measure, study
from experiments.probe_cell_role_resolution import refine, registered_records
from experiments.probe_tile_sample_scaling import role_graph
from experiments.rescore_cell_role_sources import REFERENCES, WEIGHTS, native_bank
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'cell_role_matched_mix'
QUOTA = 96


def balanced_panels(registry, held):
    families = {row['source_group'] for panel in held for row in panel.rows}
    images = {row['provenance']['image_sha256'] for panel in held for row in panel.rows}
    panels = {source:Panel(f'balanced_{source}',[],[],{},SOURCE) for source in WEIGHTS}
    counts = Counter()
    for row in sorted(registry, key=lambda r:priority('cell-role-balanced',r['id'])):
        source = row['provenance']['dataset']
        family, digest = row['source_group'], row['provenance']['image_sha256']
        if source not in panels or family in families or digest in images:
            continue
        roles = interaction_edges(SceneGraph.model_validate(row['graph']))
        if len(roles)!=1 or counts[source,roles[0].predicate]>=QUOTA:
            continue
        panel = panels[source]
        panel.rows.append(row)
        panel.graphs.append(role_graph(row).model_dump())
        counts[source,roles[0].predicate] += 1
        families.add(family)
        images.add(digest)
        if sum(counts.values())==len(panels)*2*QUOTA:
            return panels
    raise ValueError(f'Could not lock balanced source cohorts: {dict(counts)}')


def run():
    DESTINATION.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    (_,held),_ = load_panels()
    registry = json.loads((SOURCE/'selection.json').read_text())['splits']['train']
    fitting = balanced_panels(registry,held)
    raw = registered_records([*fitting.values(),*held])
    held = [refine(panel,raw) for panel in held]
    for source,panel in fitting.items():
        fitted = study(refine(panel,raw),held,destination=DESTINATION)
        atomic_json(DESTINATION/f'{source}_own_normalization.json',fitted)
    banks = {source:native_bank(DESTINATION/f'{panel.name}_weights.pt') for source,panel in fitting.items()}
    references = {source:native_bank(path)[0] for source,path in WEIGHTS.items()}
    scores = {}
    for panel in held:
        matched = REFERENCES[panel.name]
        metrics = {source:measure(panel,*bank,score_norm=references[matched]) for source,bank in banks.items()}
        paired = []
        for psg,gqa in zip(metrics['psg']['role_records'],metrics['gqa']['role_records'],strict=True):
            if psg['id']!=gqa['id']:
                raise ValueError('The two fits do not score identical reviewed cases')
            paired.append({'family':psg['family'],'difference':psg['correct']-gqa['correct'],'total':1})
        scores[panel.name] = {'reference':matched,'fits':metrics,
                              'psg_minus_gqa_role_accuracy':family_interval(paired,'difference','total',SEED,10000)}
    result = {'scope':'Refit on TRAIN with exactly one scoped edge on each graph, and 96 holding plus 96 wearing '
                      'families per source. The 6 by 6 grids and held identities are unchanged. Score both fits '
                      'with the same, panel-matched original 768-family normalization. Object coverage, '
                      'vocabulary and annotation conventions can still differ between sources.',
              'families_per_source_predicate':QUOTA,'panels':scores}
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({key:panel['psg_minus_gqa_role_accuracy'] for key,panel in result['panels'].items()},indent=2))

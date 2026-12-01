"""Test the exact native role readout with equal-size in-source and cross-source fits."""
from collections import Counter
import json
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.prepare_scoped_role_readout import interaction_edges, priority
from experiments.probe_cell_role_decoder import Panel, load_panels, study
from experiments.probe_cell_role_resolution import DESTINATION as GQA_FIT, refine, registered_records
from experiments.probe_tile_sample_scaling import role_graph
from graphbind.image_data import atomic_json
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'cell_role_source_r1'


def select(count, gqa, held, registry):
    excluded = [row for panel in [gqa, *held] for row in panel.rows]
    families = {row['source_group'] for row in excluded}
    pixels = {row['provenance']['image_sha256'] for row in excluded}
    rows = []
    graphs = []
    for row in sorted(registry, key=lambda record: priority('cell-field-psg-fit',record['id'])):
        provenance = row['provenance']
        family, digest = row['source_group'], provenance['image_sha256']
        if provenance['dataset']!='psg' or family in families or digest in pixels:
            continue
        if not interaction_edges(SceneGraph.model_validate(row['graph'])):
            continue
        rows.append(row)
        graphs.append(role_graph(row).model_dump())
        families.add(family)
        pixels.add(digest)
        if len(rows)==count:
            return Panel('psg_train',rows,graphs,{},SOURCE)
    raise ValueError(f'Only {len(rows)} eligible independent PSG families for a matched {count}-family fit')


def role_mix(panel):
    return dict(Counter(edge.predicate for code in panel.graphs
                        for edge in interaction_edges(SceneGraph.model_validate(code))))


def run():
    DESTINATION.mkdir(exist_ok=False)
    started = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    (gqa,held),_ = load_panels()
    registry = json.loads((SOURCE/'selection.json').read_text())['splits']['train']
    psg = select(len(gqa.rows),gqa,held,registry)
    raw = registered_records([psg,*held])
    protocol = {'comparator':str(GQA_FIT/'result.json'),
                'earlier_startup_failure':str(OUTPUT/'cell_role_source.log'),
                'fit_role_edge_counts':{'gqa':role_mix(gqa),'psg':role_mix(psg)},
                'scope':'Hold both natural held panels and the sixth-resolution architecture fixed. Draw the same '
                        'number of separate PSG original TRAIN families using the same role eligibility. The data '
                        'sources may differ in annotation vocabulary, coverage and role mix. They share no fitting '
                        'family or exact photo. Run the same grouped calibration and final fit.'}
    atomic_json(DESTINATION/'protocol.json',protocol)
    result = study(refine(psg,raw),[refine(panel,raw) for panel in held],destination=DESTINATION)
    old_split = json.loads((GQA_FIT/'natural_train_split.json').read_text())
    new_split = json.loads((DESTINATION/'psg_train_split.json').read_text())
    if old_split['held_ids']!=new_split['held_ids'] or len(old_split['fitting_families'])!=len(new_split['fitting_families']):
        raise ValueError('Source comparison changed the fitting count or held identities')
    result['seconds'] = time.monotonic()-started
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({key:{'fve':panel['fve'],'contrasts':panel['contrasts'],'actor_accuracy':panel['role_accuracy']}
                      for key,panel in result['panels'].items()},indent=2))

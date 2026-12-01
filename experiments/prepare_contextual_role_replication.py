"""Lock a second corroborated natural panel from the registered external TRAIN data."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from PIL import Image

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.prepare_scoped_role_readout import contact_sheets, priority, scoped_graph
from experiments.probe_concordant_natural_roles import corroboration, foil_candidate, restricted_graph
from experiments.probe_contextual_role_target import DESTINATION as ORIGINAL, panels
from experiments.probe_difficult_visual_roles import DESTINATION as DIFFICULT
from experiments.probe_tile_sample_scaling import previous_families
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import registered_coco_pixels
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'contextual_role_replication'
REGISTERED = SOURCE.parents[1]/'data/pretraining/external_v1/train.jsonl'
TRANSFER_FAMILIES = 64
MINIMUM_GAIN = .01
ROLE_ACCURACY = .70


def eligible_rows(excluded):
    by_hash = defaultdict(dict)
    with REGISTERED.open() as source:
        for line in source:
            row = json.loads(line)
            prov = row['provenance']
            if (row['source_group'] not in excluded and prov['dataset'] in {'gqa','psg'}
                    and any(e['predicate'] in {'holding','wearing'} and e['status']=='present' for e in row['graph']['edges'])):
                by_hash[prov['image_sha256']][prov['dataset']] = row
    available = []
    for scopes in by_hash.values():
        if set(scopes)!={'gqa','psg'}:
            continue
        psg,gqa = (scopes[s] for s in ('psg','gqa'))
        if psg['source_group']!=gqa['source_group']:
            raise ValueError('Registered annotation scopes disagree on family')
        matches = corroboration(SceneGraph.model_validate(psg['graph']),SceneGraph.model_validate(gqa['graph']))
        if matches:
            available.append((psg,gqa['id'],matches))
    ranked = sorted(available,key=lambda item:priority('contextual-replication-family',item[0]['source_group']+item[0]['id']))
    families = {}
    for item in ranked:
        families.setdefault(item[0]['source_group'],item)
    return list(families.values())


def materialize(candidate):
    row, other_id, matches = candidate
    path = registered_coco_pixels(row['image_path'],row['provenance']['image_sha256'],DESTINATION/'pixels')
    source_graph = SceneGraph.model_validate(row['graph'])
    with Image.open(path) as photo:
        raw = scoped_graph(source_graph,photo.size)
    agreed = restricted_graph(raw,matches)
    foil = foil_candidate(row,source_graph,raw,agreed)
    return row | {'graph':agreed.model_dump(),'gqa_record':other_id,'registered_pixels':str(path),
                  'corroboration':matches},foil


def prepare():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    original_panels = list(panels())
    original_psg = original_panels[-1]
    excluded = previous_families()
    excluded.update(r['source_group'] for p in original_panels for r in p.rows)
    excluded.update(r['source_group'] for r in json.loads((DIFFICULT/'protocol.json').read_text())['rows'])
    old_splits = json.loads((SOURCE/'selection.json').read_text())['splits']
    excluded.update(r['source_group'] for key in ('joint','dev','final') for r in old_splits[key])
    available = eligible_rows(excluded)
    if len(available)<TRANSFER_FAMILIES+16:
        raise ValueError(f'Only {len(available)} fresh corroborated families are available')
    lock = {'registered_file':str(REGISTERED),'fit_cache':str(ORIGINAL/'corroborated_psg_vectors.pt'),
            'fit_ids':[r['id'] for r in original_psg.train],
            'transfer_ids':[r['id'] for r,_,_ in available[:TRANSFER_FAMILIES]],
            'potential_review_ids':[r['id'] for r,_,_ in available[TRANSFER_FAMILIES:]],
            'gates':{'positive_fve':True,'fve_gain_over_location_at_least':MINIMUM_GAIN,
                     'both_bound_contrast_lower_limits_above_zero':True,'reviewed_accuracy_at_least':ROLE_ACCURACY,
                     'reviewed_accuracy_lower_limit_above':.50},
            'scope':'Freeze the original corroborated PSG fit and selection grid. Choose new registered TRAIN families '
                    'by a seeded order before any activation is extracted, disjoint from both initial natural panels '
                    'and the earlier reviewed or reserved families. The primary target is the frozen contextual prefill. '
                    'The unchanged native full tensor is a separately required outcome. Box information never enters either target.'}
    atomic_json(DESTINATION/'locked_selection.json',lock)
    with ThreadPoolExecutor(max_workers=6) as pool:
        prepared = list(pool.map(materialize,available))
    transfer = [r for r,_ in prepared[:TRANSFER_FAMILIES]]
    review_rows = [(r,item) for r,item in prepared[TRANSFER_FAMILIES:] if item is not None]
    review = [r for r,_ in review_rows]
    candidates = [item for _,item in review_rows]
    protocol = lock | {'transfer':transfer,'review':review,'review_candidates':candidates}
    atomic_json(DESTINATION/'protocol.json',protocol)
    contact_sheets(candidates,{r['id']:r for r in review},DESTINATION,pixel_directory=DESTINATION/'pixels')
    atomic_json(DESTINATION/'state.json',{'stage':'awaiting_visual_review','transfer':len(transfer),'review_candidates':len(review)})
    return protocol


if __name__=='__main__':
    protocol = prepare()
    print(json.dumps({k:len(protocol[k]) for k in ('fit_ids','transfer','review')},indent=2))

"""Test whether more natural fitting families make the spatial role readout useful."""
import json
from pathlib import Path
import time

from PIL import Image
import torch

from experiments.calibrate_relational_target import OUTPUT,SOURCE
from experiments.prepare_scoped_role_readout import interaction_edges,priority,scoped_graph
from experiments.probe_difficult_visual_roles import DESTINATION as CHALLENGE
from experiments.probe_shared_tile_decoder import evaluate
from experiments.train_relational_residual import reviewed_reassignment
from graphbind.image_data import atomic_json
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'tile_sample_scaling'
FITS = (128,768)
HELD = 64


def previous_families():
    excluded = set()
    for name in ('gqa_readiness_cohort','psg_readiness_cohort'):
        path = OUTPUT/name/'manifest.json'
        manifest = json.loads(path.read_text())
        excluded.update(row['source_group'] for key in ('train','development') for row in manifest[key])
    for name in ('scoped_natural_role_readout','scoped_psg_role_readout_r1','concordant_natural_roles'):
        manifest = json.loads((OUTPUT/name/'protocol.json').read_text())['splits']
        excluded.update(r['source_group'] for key in manifest for r in manifest[key])
    previous = json.loads((OUTPUT/'visual_role_grounding'/'protocol.json').read_text())
    excluded.update(r['family'] for key in ('train','reviewed') for r in previous[key])
    return excluded


def role_graph(row):
    path = SOURCE/'pixels'/Path(row['image_path']).name
    with Image.open(path) as image:
        return scoped_graph(SceneGraph.model_validate(row['graph']),image.size)


def select():
    excluded = previous_families()
    challenge = json.loads((CHALLENGE/'protocol.json').read_text())
    decisions = json.loads((CHALLENGE/'visual_decisions.json').read_text())['reviews']
    held_cases = [c for c in challenge['candidates'] if c['id'].startswith('gqa:') and decisions[c['id']]['decision']=='accepted']
    challenge_rows = {row['id']:row for row in challenge['rows']}
    challenge_families = {r['source_group'] for r in challenge_rows.values()}
    eligible = []
    claimed = set()
    claimed_photos = {r['provenance']['image_sha256'] for r in challenge_rows.values()}
    for row in sorted(json.loads((SOURCE/'selection.json').read_text())['splits']['train'],
                      key=lambda r:priority('tile-size-fit',r['id'])):
        family = row['source_group']
        photo = row['provenance']['image_sha256']
        if row['provenance']['dataset']!='gqa' or family in claimed|challenge_families or photo in claimed_photos:
            continue
        graph = SceneGraph.model_validate(row['graph'])
        if not interaction_edges(graph):
            continue
        eligible.append(row)
        claimed.add(family)
        claimed_photos.add(photo)
    fresh = [r for r in eligible if r['source_group'] not in excluded]
    transfer = fresh[:HELD]
    if len(transfer)!=HELD:
        raise ValueError('Fresh role transfer cohort is too small')
    reserved = {r['source_group'] for r in transfer}
    train = [r for r in eligible if r['source_group'] not in reserved][:max(FITS)]
    if len(train)!=max(FITS):
        raise ValueError('Insufficient independent natural fitting families')
    role_rows,foils,omitted = [],[],[]
    for case in held_cases:
        row = challenge_rows[case['id']]
        graph = role_graph(row)
        try:
            wrong = reviewed_reassignment(graph,case)
        except ValueError as exc:
            if 'isomorphic' not in str(exc):
                raise
            omitted.append(case['id'])
            continue
        role_rows.append(row | {'graph':graph.model_dump()})
        foils.append(wrong.model_dump())
    if not role_rows:
        raise ValueError('No visually accepted case distinguishes its foil in the coarse graph')
    return {'train':[r | {'graph':role_graph(r).model_dump()} for r in train],
            'transfer':[r | {'graph':role_graph(r).model_dump()} for r in transfer],
            'reviewed':role_rows,'foils':foils,'isomorphic_reviewed_cases':omitted,
            'target_sizes':FITS,'scope':'New photo-family FVE holdout within the original global TRAIN pool. '
                    'The nested TRAIN settings use one GQA instance/annotation record per image, with no held families. '
                    'The independent visual role check uses the already reviewed GQA subset of the difficult panel, this time '
                    'with a decoder fit. Isomorphic cases are logged and cannot contribute to the actor-choice metric.'}


def run():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    protocol = select()
    atomic_json(DESTINATION/'protocol.json',protocol)
    results = {}
    started = time.monotonic()
    transfer,review = protocol['transfer'],protocol['reviewed']
    positions = list(range(len(transfer),len(transfer)+len(review)))
    foils = [SceneGraph.model_validate(g) for g in protocol['foils']]
    for count in FITS:
        train = protocol['train'][:count]
        rows = train+transfer+review
        if (len({r['source_group'] for r in rows})!=len(rows)
                or len({r['provenance']['image_sha256'] for r in rows})!=len(rows)):
            raise ValueError('A natural fitting family or exact photo appears in another split')
        atomic_json(DESTINATION/'state.json',{'stage':'fitting','train_families':count,'transfer_families':len(transfer)})
        fit = evaluate(rows,len(train),len(transfer),[SceneGraph.model_validate(r['graph']) for r in rows],
                       foils,positions,SOURCE)
        atomic_json(DESTINATION/f'fit_{count}.json',fit)
        results[str(count)] = fit
    result = {'scales':results,'seconds':time.monotonic()-started,'transfer_families':len(transfer),
              'reviewed_families':len(review),'isomorphic_reviewed_cases':protocol['isomorphic_reviewed_cases']}
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    torch.set_num_threads(10)
    x = run()
    print(json.dumps({k:{m:v[m] for m in ('fve','contrasts','role_accuracy')}
                      for k,v in x['scales'].items()},indent=2))

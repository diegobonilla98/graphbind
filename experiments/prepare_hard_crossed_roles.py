"""Find fresh registered photos where ordinary geometry struggles with two assignments."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from PIL import Image
from requests import RequestException

from experiments.calibrate_relational_target import SOURCE
from experiments.prepare_crossed_natural_roles import (
    MAX_NEAR_GAP, OUT as FIRST, candidate_edges, distance_gap, prior_families, priority, review_sheets, swapped_graph,
)
from experiments.prepare_scoped_role_readout import padded_box, scoped_graph
from experiments.probe_crossed_natural_roles import relative_box
from experiments.probe_scoped_role_readout import descriptors
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import registered_coco_pixels
from graphbind.schema import SceneGraph


OUT = FIRST/'hard_geometry'
REGISTRY = SOURCE.parents[1]/'data/pretraining/external_v1/train.jsonl'
MAX_CENTRE_GAP = .35
MAX_RELATIVE_MARGIN = .13
MAX_FAMILIES = 40


def relative_margin(boxes, stats):
    a,b,x,y = boxes

    def distance(actor,item):
        return sum((v-m)**2/s for v,m,s in zip(relative_box(actor,item),stats['mean'],stats['variance'],strict=True))

    correct = distance(a,x)+distance(b,y)
    crossed = distance(a,y)+distance(b,x)
    return (crossed-correct)/max(crossed,correct,1e-9)


def materialize(choice):
    row = choice['row']
    digest = row['provenance']['image_sha256']
    try:
        path = registered_coco_pixels(row['image_path'],digest,OUT/'pixels')
        with Image.open(path) as image:
            size = image.size
        graph = scoped_graph(SceneGraph.model_validate(row['graph']),size)
        foil = swapped_graph(graph,choice)
        if canonical_graph_json(graph)==canonical_graph_json(foil):
            return {'rejected':'canonical exchange symmetry','id':row['id']}
        if any(descriptors(graph,k)!=descriptors(foil,k) for k in ('inventory','location','unbound_interaction')):
            raise ValueError('Crossed case changes the actor-blind descriptors')
        positions = [padded_box(box,size) for box in choice['boxes']]
        gap = distance_gap(positions)
        if abs(gap)>MAX_CENTRE_GAP:
            return {'rejected':'aspect-ratio correction exceeded the center-gap limit','id':row['id'],'gap':gap}
        if gap>0 and choice['relative_margin']>=MAX_RELATIVE_MARGIN:
            return {'rejected':'both geometry controls prefer the source assignment','id':row['id'],'gap':gap}
        return choice | {'row':row | {'graph':graph.model_dump(),'registered_pixels':str(path)},
                         'crossed_graph':foil.model_dump(),'padded_boxes':positions,
                         'distance_gap':gap,'near':abs(gap)<=MAX_NEAR_GAP}
    except (OSError, RequestException) as error:
        return {'rejected':f'{type(error).__name__}: {error}','id':row['id']}


def run():
    OUT.mkdir(exist_ok=False)
    fit_file = FIRST/'scored/precommit.json'
    fit = json.loads(fit_file.read_text())['geometry_fit']
    selected = json.loads((SOURCE/'selection.json').read_text())['splits']
    excluded = prior_families() | {r['source_group'] for group in selected.values() for r in group}
    proposals = []
    with REGISTRY.open() as lines:
        for line in lines:
            row = json.loads(line)
            source = row['provenance']['dataset']
            if (source not in ('gqa','psg') or row['source_group'] in excluded
                    or Path(row['image_path']).parent.name not in ('train2017','val2017')):
                continue
            for c in candidate_edges(row):
                a = relative_margin(c['boxes'],fit[source+':'+c['predicate']])
                g = distance_gap(c['boxes'])
                if abs(g)<=MAX_CENTRE_GAP and (a<MAX_RELATIVE_MARGIN or g<=0):
                    proposals.append(c | {'row':row,'source':source,'relative_margin':a,'raw_gap':g})
    ranks = lambda r:(not (r['relative_margin']<=0 and r['raw_gap']<=0),
                      r['relative_margin']>0 and r['raw_gap']>0,
                      priority('hard-crossed-external',r['row']['id']+repr(r['keys'])))
    chosen = {}
    for entry in sorted(proposals,key=ranks):
        chosen.setdefault(entry['row']['source_group'],entry)
        if len(chosen)==MAX_FAMILIES:
            break
    atomic_json(OUT/'precommit.json',{'geometry_fit_sha256':image_sha256(fit_file),'registry_sha256':image_sha256(REGISTRY),
        'original_v26_excluded':len(excluded),'raw_proposals':len(proposals),'max_center_gap':MAX_CENTRE_GAP,
        'max_relative_margin':MAX_RELATIVE_MARGIN,'ids':[r['row']['id'] for r in chosen.values()],
        'scope':'Use only previously uncached released TRAIN families, with the initial experiment’s box fit frozen. '
                'Exact pixels verified from existing registrations. Review the asserted and crossed pairings before '
                'any target extraction or graph scoring.'})
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(materialize,chosen.values()))
    review = [r for r in results if 'rejected' not in r]
    atomic_json(OUT/'protocol.json',{'fit_protocol_sha256':image_sha256(FIRST/'protocol.json'),'review':review,
        'rejected':[r for r in results if 'rejected' in r]})
    review_sheets(review,OUT)


if __name__=='__main__':
    run()

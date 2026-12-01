"""Sample further role coverage from the exact cached PSG training split."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from PIL import Image
import torch

from experiments.prepare_scoped_role_readout import LOCATION, scoped_graph
from experiments.probe_natural_role_support_refit import ITEMS, OUT, SOURCE, priority, render_review, run
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.schema import SceneGraph

DESTINATION = OUT/'psg_support_dose'
MAX_PER_ITEM = 12


def prepare():
    DESTINATION.mkdir(exist_ok=False)
    plan = OUT/'cached_role_support_pool.json'
    candidate = json.loads(plan.read_text())['candidates']
    train = {r['id']:r for r in json.loads((SOURCE/'selection.json').read_text())['splits']['train']}
    rows = []
    for target in ITEMS:
        by_layout = defaultdict(list)
        for c in candidate[f'psg/{target}']:
            if not c['other_person_in_a_distinct_region']:
                continue
            raw = train[c['id']]
            photo = SOURCE/'pixels'/Path(raw['image_path']).name
            with Image.open(photo) as image:
                size = image.size
            visual = SceneGraph.model_validate(raw['graph'])
            g = scoped_graph(visual,size)
            by_node = {n.id:n for n in visual.nodes}
            positions = {e.source:e.target for e in g.edges if e.predicate==LOCATION}
            actual,item = c['holder'],c['item']
            options = [i for i,p in positions.items() if i!=actual and by_node[i].label=='person'
                       and p != positions[actual] and not any(e.source==i and e.target==item and e.predicate=='holding'
                                                            for e in visual.edges)]
            if not options:
                continue
            def area(n):
                x0,y0,x1,y1 = by_node[n].box
                return (x1-x0)*(y1-y0)
            if area(item) < .0009:
                continue
            rival = max(options,key=lambda a:area(a))
            layout = (positions[actual],positions[rival],positions[item])
            by_layout[layout].append((c,raw,photo,size,visual,g,rival))
        ranking = []
        for entries in by_layout.values():
            entries.sort(key=lambda e:priority('psg-source-dose',e[0]['id']))
            ranking.extend((i,e) for i,e in enumerate(entries))
        for _,(c,raw,photo,size,visual,g,rival) in sorted(ranking,key=lambda pair:(pair[0],priority(
                'diverse-psg-role',pair[1][0]['id'])))[:MAX_PER_ITEM]:
            item,source = c['item'],c['holder']
            visual_by_node = {n.id:n for n in visual.nodes}
            edges = [edge.model_copy(update={'source':rival}) if edge.source==source and edge.target==item
                     and edge.predicate=='holding' else edge for edge in g.edges]
            foil = SceneGraph(nodes=g.nodes,edges=edges)
            if canonical_graph_json(g)==canonical_graph_json(foil):
                raise ValueError('Selected graph loses actor identity after canonicalization')
            if image_sha256(photo)!=c['image_sha256']:
                raise ValueError('Source review image does not match the previous cache identity')
            w,h = size
            boxes = {}
            for key,node in [('holder',source),('foil',rival),('item',item)]:
                l,t,r,b = visual_by_node[node].box
                boxes[key] = {'bbox':[l*w,t*h,(r-l)*w,(b-t)*h]}
            row = raw | {'graph':g.model_dump(),'registered_pixels':str(photo),'fit_role':'holding','held_item':target}
            rows.append({'image_id':raw['id'],'item_label':target,'split':'psg_donor','row':row,
                         'foil':foil.model_dump(),'path':str(photo),'size':size,'box_annotations':boxes,'gap':None})
    if len({r['row']['source_group'] for r in rows})!=len(rows):
        raise ValueError('An exact family was selected in both item strata')
    atomic_json(DESTINATION/'review_manifest.json',{'candidate_pool_sha256':image_sha256(plan),
        'source_sha256':image_sha256(Path(__file__)),'cases':rows,
        'scope':'Lock up to 12 cached PSG positives per item, before reviewing the source image. '
                'Prefer distinct holder, foil and object location layouts. Swaps train a counterfactual control only '
                'when visual review distinguishes the actual holder.'})
    render_review(rows,DESTINATION)
    print(Counter(r['item_label'] for r in rows))


def score():
    manifest = DESTINATION/'review_manifest.json'
    rows = json.loads(manifest.read_text())['cases']
    reviewed = json.loads((DESTINATION/'visual_decisions.json').read_text())
    if reviewed['review_manifest_sha256']!=image_sha256(manifest):
        raise ValueError('PSG donor approval no longer matches the reviewed photographs')
    decision = reviewed['decisions']
    if set(decision)!={r['image_id'] for r in rows}:
        raise ValueError('Every nominee requires a visual decision')
    qualified = [r for r in rows if decision[r['image_id']]['accepted']]
    pairs = [(r['row'],SceneGraph.model_validate(r['foil'])) for r in qualified]
    counts = Counter(r['item_label'] for r in qualified)
    if any(counts[i]<5 for i in ITEMS):
        raise ValueError('At least five independently reviewed existing-training donors per object are needed')
    run(destination=DESTINATION,alternate_donors=(pairs,{r['image_id']:r for r in qualified}))


if __name__=='__main__':
    torch.set_num_threads(6)
    score()

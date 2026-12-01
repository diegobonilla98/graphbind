"""Compare raw and independently corroborated role edges on the same natural images."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

from PIL import Image
import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_scoped_role_readout import (LOCATION, contact_sheets, interaction_edges,
                                                    priority, scoped_graph)
from experiments.probe_scoped_role_readout import descriptors, measure, normalized_targets, scoped_kernels
from experiments.train_relational_residual import reviewed_reassignment
from graphbind.image_data import atomic_json, image_sha256
from graphbind.region_completion import box_iou
from graphbind.relational_evaluation import family_interval
from graphbind.schema import Edge, SceneGraph

DESTINATION = OUTPUT/'concordant_natural_roles'
BOX_IOU = .50
TRANSFER_FAMILIES = 32
REVIEW_FAMILIES = 24
MINIMUM_GAIN = .01
VIEWS = ('inventory','location','interaction','unbound_interaction')


def edge_key(edge: Edge) -> tuple[str,str,str]:
    return edge.source,edge.predicate,edge.target


def corroboration(psg: SceneGraph, gqa: SceneGraph) -> list[dict]:
    """Align directed source positives using both independently supplied instance boxes."""
    psg_nodes = {n.id:n for n in psg.nodes}
    gqa_nodes = {n.id:n for n in gqa.nodes}
    result = []
    other_edges = interaction_edges(gqa)
    for p in interaction_edges(psg):
        subject, item = psg_nodes[p.source],psg_nodes[p.target]
        if subject.box is None or item.box is None:
            continue
        proposals = []
        for g in other_edges:
            other_subject, other_item = gqa_nodes[g.source],gqa_nodes[g.target]
            if (g.predicate!=p.predicate or other_item.label!=item.label
                    or other_subject.box is None or other_item.box is None):
                continue
            person_overlap = box_iou(subject.box,other_subject.box)
            item_overlap = box_iou(item.box,other_item.box)
            if min(person_overlap,item_overlap)>=BOX_IOU:
                proposals.append((person_overlap*item_overlap,edge_key(g),person_overlap,item_overlap))
        if proposals:
            _, other, p_iou, i_iou = max(proposals)
            result.append({'psg':edge_key(p),'gqa':other,'actor_iou':p_iou,'item_iou':i_iou})
    return result


def restricted_graph(graph: SceneGraph, matches: list[dict]) -> SceneGraph:
    keep = {tuple(record['psg']) for record in matches}
    return SceneGraph(nodes=graph.nodes,edges=[e for e in graph.edges if e.predicate==LOCATION or edge_key(e) in keep])


def foil_candidate(row: dict, psg: SceneGraph, raw: SceneGraph, agreed: SceneGraph) -> dict | None:
    nodes = {n.id:n for n in psg.nodes}
    seen = {edge_key(e) for e in psg.edges if e.status!='absent'}
    for edge in sorted(interaction_edges(agreed),key=edge_key):
        subject, item = nodes[edge.source],nodes[edge.target]
        alternatives = [n for n in psg.nodes if n.id not in {subject.id,item.id} and n.label==subject.label
                        and n.box is not None and box_iou(n.box,subject.box) < .30
                        and (n.id,edge.predicate,item.id) not in seen]
        for foil in sorted(alternatives,key=lambda n:(-box_iou(n.box,item.box),n.id)):
            switch = {'source':subject.id,'target':item.id,'predicate':edge.predicate,'wrong_source':foil.id}
            try:
                raw_foil = reviewed_reassignment(raw,switch)
                agreed_foil = reviewed_reassignment(agreed,switch)
            except ValueError as error:
                if 'isomorphic' not in str(error):
                    raise
                continue
            return switch | {'id':row['id'],'labels':[subject.label,item.label,foil.label],
                             'boxes':[subject.box,item.box,foil.box],
                             'raw_wrong_graph':raw_foil.model_dump(),'agreed_wrong_graph':agreed_foil.model_dump()}
    return None


def previously_used_families() -> tuple[set[str],set[str]]:
    prior_train, prior_eval = set(),set()
    for name in ('gqa_readiness_cohort','psg_readiness_cohort'):
        manifest = json.loads((OUTPUT/name/'manifest.json').read_text())
        prior_train.update(r['source_group'] for r in manifest['train'])
        prior_eval.update(r['source_group'] for r in manifest['development'])
    for name in ('scoped_natural_role_readout','scoped_psg_role_readout_r1'):
        manifest = json.loads((OUTPUT/name/'protocol.json').read_text())['splits']
        prior_train.update(r['source_group'] for r in manifest['train'])
        prior_eval.update(r['source_group'] for split in ('review','transfer') for r in manifest[split])
    return prior_train,prior_eval


def prepare() -> dict:
    DESTINATION.mkdir(parents=True,exist_ok=True)
    if any(DESTINATION.iterdir()):
        raise FileExistsError('Retain earlier concordance inputs and results')
    prior_train, prior_eval = previously_used_families()
    records = json.loads((SOURCE/'selection.json').read_text())['splits']['train']
    coupled = defaultdict(dict)
    for row in sorted(records,key=lambda r:priority('concordance-source',r['id'])):
        provenance = row['provenance']
        coupled[provenance['image_sha256']].setdefault(provenance['dataset'],row)
    eligible = []
    for pair in coupled.values():
        if set(pair)!= {'gqa','psg'}:
            continue
        row, other = pair['psg'],pair['gqa']
        if row['source_group']!=other['source_group']:
            raise ValueError('Corresponding annotation scopes disagree on family')
        psg,gqa = (SceneGraph.model_validate(record['graph']) for record in (row,other))
        matches = corroboration(psg,gqa)
        if not matches:
            continue
        path = SOURCE/'pixels'/Path(row['image_path']).name
        with Image.open(path) as photo:
            raw = scoped_graph(psg,photo.size)
        agreed = restricted_graph(raw,matches)
        example = row | {'graph':raw.model_dump(),'agreed_graph':agreed.model_dump(),
                         'gqa_record':other['id'],'corroboration':matches}
        eligible.append((example,foil_candidate(row,psg,raw,agreed)))
    eligible.sort(key=lambda p:priority('concordance-family',p[0]['source_group']))
    family_examples = {}
    for row,foil in eligible:
        family_examples.setdefault(row['source_group'],(row,foil))
    eligible = list(family_examples.values())
    fresh = [(r,f) for r,f in eligible if r['source_group'] not in prior_eval | prior_train]
    transfer = [r for r,_ in fresh[:TRANSFER_FAMILIES]]
    review = [(r,f) for r,f in fresh[TRANSFER_FAMILIES:] if f is not None][:REVIEW_FAMILIES]
    withheld = {r['source_group'] for r in transfer+[r for r,_ in review]}
    train = [r for r,_ in eligible if r['source_group'] not in withheld | prior_eval]
    if len(transfer)!=TRANSFER_FAMILIES or len(train)<48 or len(review)<12:
        raise ValueError(f'Insufficient disjoint concordance families: train={len(train)} transfer={len(transfer)} review={len(review)}')
    splits = {'train':train,'transfer':transfer,'review':[r for r,_ in review]}
    for row in train+transfer+splits['review']:
        path = SOURCE/'pixels'/Path(row['image_path']).name
        digest = row['provenance']['image_sha256']
        if image_sha256(path)!=digest or not (SOURCE/'native_features'/f'{digest}.pt').is_file():
            raise ValueError(f'Registered photo or features missing for {row["id"]}')
    report = {'eligible_families':len(eligible),'eligible_fresh_families':len(fresh),
              'counts':{split:len(rows) for split,rows in splits.items()}, 'splits':splits,
              'corroborated_roles':{split:dict(Counter(m['psg'][1] for r in rows for m in r['corroboration']))
                                    for split,rows in splits.items()},'box_iou':BOX_IOU,'minimum_useful_fve_gain':MINIMUM_GAIN,
              'scope':'Source positives must match on predicate, target category and both physical endpoints across PSG and GQA. '
                      'Both views keep all PSG object and location facts on identical registered pixels. Uncorroborated facts '
                      'are excluded in one view without assigning absence labels. Fit and held evaluations are family disjoint. '
                      'No reserved final input is used.'}
    atomic_json(DESTINATION/'protocol.json',report)
    foils = [f for _,f in review]
    atomic_json(DESTINATION/'review_candidates.json',foils)
    contact_sheets(foils,{r['id']:r for r,_ in review},DESTINATION)
    return {k:v for k,v in report.items() if k!='splits'}


def run() -> dict:
    if (DESTINATION/'result.json').exists():
        raise FileExistsError('Retain the earlier concordance result')
    protocol = json.loads((DESTINATION/'protocol.json').read_text())
    decisions = json.loads((DESTINATION/'visual_decisions.json').read_text())['reviews']
    candidates = {f['id']:f for f in json.loads((DESTINATION/'review_candidates.json').read_text())}
    if set(decisions)!=set(candidates):
        raise ValueError('Every proposed foil requires a recorded visual decision')
    train, transfer, review = (protocol['splits'][split] for split in ('train','transfer','review'))
    review = [r for r in review if decisions[r['id']]['decision']=='accepted']
    if not review:
        raise ValueError('The role readout requires at least one visually confirmed pair')
    rows = train+transfer+review
    fit_count, transfer_count = len(train),len(transfer)
    foils = [candidates[r['id']] for r in review]
    role_queries = list(range(transfer_count,transfer_count+len(foils)))
    for key in (lambda r:r['source_group'],lambda r:r['provenance']['image_sha256']):
        if len({key(r) for r in rows})!=len(rows):
            raise ValueError('Readout inputs overlap by family or pixels')
    started = time.monotonic()
    targets, contract = normalized_targets(rows,fit_count)
    views = {}
    for view,source in (('raw','graph'),('agreed','agreed_graph')):
        graphs = [SceneGraph.model_validate(row[source]) for row in rows]
        wrong = [SceneGraph.model_validate(f[f'{view}_wrong_graph']) for f in foils]
        for actual, alternative in zip(graphs[-len(foils):],wrong):
            if descriptors(actual,'unbound_interaction')!=descriptors(alternative,'unbound_interaction'):
                raise ValueError('Role foil must preserve all location and unbound interaction inputs')
        kernels = scoped_kernels(graphs,wrong,fit_count,scopes=VIEWS)
        views[view] = {key:measure(v,rows,fit_count,transfer_count,kernels,foils,role_queries)
                       for key,v in targets.items()}
    contrasts = {}
    for key in targets:
        raw, agreed = views['raw'][key]['transfer_records'],views['agreed'][key]['transfer_records']
        for original,corroborated in zip(raw,agreed):
            if (original['id']!=corroborated['id'] or original['baseline']!=corroborated['baseline']
                    or original['location_error']!=corroborated['location_error']):
                raise ValueError('Corroborating actions changed the image target, inventory or locations')
        records = [second | {'agreement_gain':first['interaction_error']-second['interaction_error'],
                             'binding_gain':second['unbound_interaction_error']-second['interaction_error']}
                   for first,second in zip(raw,agreed)]
        contrasts[key] = {'agreed_minus_raw':family_interval(records,'agreement_gain','baseline',SEED,10000),
                          'bound_minus_unbound_agreed':family_interval(records,'binding_gain','baseline',SEED,10000)}
        interaction = views['agreed'][key]['scopes']['interaction']
        contrasts[key]['diagnostic_pass'] = all((interaction['fve']>0,
            interaction['vs_location']['estimate']>=protocol['minimum_useful_fve_gain'],
            interaction['vs_location']['ci95'][0]>0,interaction['role_accuracy']['ci95'][0]>.5,
            contrasts[key]['bound_minus_unbound_agreed']['ci95'][0]>0))
    result = {'views':views,'contrasts':contrasts,'target_contract':contract,
              'fit_families':fit_count,'transfer_families':transfer_count,'reviewed_foils':len(review),
              'seconds':time.monotonic()-started,'scope':'Supplied natural graphs with two label sources. True and foil relationships change '
                      'who acts, with the target item, predicate, visual features, locations and attributed inventory all held fixed.'}
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__ == '__main__':
    torch.set_num_threads(5)
    print(json.dumps(run()['contrasts'],indent=2))

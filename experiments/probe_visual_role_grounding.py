"""Test whether frozen vision adds to geometry when predicting the actor of a known item."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

from PIL import Image
import torch
from torch.nn.functional import normalize

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_scoped_role_readout import GRID, interaction_edges, padded_box, priority
from experiments.probe_psg_spatial_factors import ALPHAS, weights
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'visual_role_grounding'
FAMILIES_PER_SOURCE_ROLE = 128
REVIEW_DIRECTORIES = ('scoped_natural_role_readout','scoped_psg_role_readout_r1','concordant_natural_roles')


def photo_size(row: dict) -> tuple[int,int]:
    with Image.open(SOURCE/'pixels'/Path(row['image_path']).name) as image:
        return image.size


def review_panel() -> list[dict]:
    result = []
    for name in REVIEW_DIRECTORIES:
        path = OUTPUT/name
        members = {r['id']:r for r in json.loads((path/'protocol.json').read_text())['splits']['review']}
        decisions = json.loads((path/'visual_decisions.json').read_text())['reviews']
        for case in json.loads((path/'review_candidates.json').read_text()):
            if decisions[case['id']]['decision']!='accepted':
                continue
            row = members[case['id']]
            size = photo_size(row)
            subject,item,foil = [padded_box(box,size) for box in case['boxes']]
            result.append({'row':row,'panel':name,'predicate':case['predicate'],'item_label':case['labels'][1],
                           'subject_box':subject,'item_box':item,'foil_box':foil})
    for key in (lambda r:r['row']['source_group'],lambda r:r['row']['provenance']['image_sha256']):
        if len({key(case) for case in result})!=len(result):
            raise ValueError('Observed role panels overlap by family or photo')
    return result


def training_positives(rows: list[dict], held: list[dict]) -> list[dict]:
    wanted = {(source,role) for source in ('psg','gqa') for role in ('holding','wearing')}
    count = Counter()
    families = {case['row']['source_group'] for case in held}
    hashes = {case['row']['provenance']['image_sha256'] for case in held}
    result = []
    for row in sorted(rows,key=lambda r:priority('visual-actor-training',r['id'])):
        source = row['provenance']['dataset']
        family, digest = row['source_group'],row['provenance']['image_sha256']
        if family in families or digest in hashes:
            continue
        graph = SceneGraph.model_validate(row['graph'])
        nodes = {node.id:node for node in graph.nodes}
        options = [e for e in interaction_edges(graph) if (source,e.predicate) in wanted
                   and count[source,e.predicate]<FAMILIES_PER_SOURCE_ROLE and nodes[e.source].box is not None
                   and nodes[e.target].box is not None]
        if not options:
            continue
        edge = min(options,key=lambda e:(count[source,e.predicate],priority(row['id'],e.source+':'+e.target)))
        subject,item = nodes[edge.source],nodes[edge.target]
        size = photo_size(row)
        result.append({'row':row,'predicate':edge.predicate,'item_label':item.label,
                       'subject_box':padded_box(subject.box,size),'item_box':padded_box(item.box,size)})
        count[source,edge.predicate] += 1
        families.add(family)
        hashes.add(digest)
        if len(result)==FAMILIES_PER_SOURCE_ROLE*len(wanted):
            break
    if len(result)!=FAMILIES_PER_SOURCE_ROLE*len(wanted):
        raise ValueError(f'Insufficient cached positive role examples: {count}')
    return result


def centre(box):
    x1,y1,x2,y2=box
    return (x1+x2)/2,(y1+y2)/2


def grid_pool_weights(box) -> torch.Tensor:
    """Overlap area with each cell in the fixed input grid."""
    x1,y1,x2,y2=box
    left = torch.arange(GRID,dtype=torch.float32)/GRID
    right = left+1/GRID
    overlaps = lambda lo,hi:(right.clamp(max=hi)-left.clamp(min=lo)).clamp_min(0)
    values = torch.outer(overlaps(y1,y2),overlaps(x1,x2)).flatten()
    if values.sum()<=0:
        raise ValueError('The supplied region does not overlap the frozen visual grid')
    return values/values.sum()


def visual_tensors(cases: list[dict]) -> dict:
    contract = NativeFeatureContract()
    values = {'global':[],'localized':[],'shifted':[]}
    for case in cases:
        image = feature_for(case['row'],SOURCE,contract).levels.float()
        original = case['item_box']
        expanded = tuple(max(0,z-1/GRID) if i<2 else min(1,z+1/GRID) for i,z in enumerate(original))
        weights = torch.stack([grid_pool_weights(box) for box in (original,expanded)])
        shifted = image.reshape(len(contract.levels),GRID,GRID,contract.channels).roll((GRID//2,GRID//2),(1,2)).flatten(1,2)
        values['global'].append(image.mean(dim=1))
        values['localized'].append(torch.einsum('at,ltc->alc',weights,image).flatten(0,1))
        values['shifted'].append(torch.einsum('at,ltc->alc',weights,shifted).flatten(0,1))
    return {name:normalize(torch.stack(items),dim=-1).flatten(1) for name,items in values.items()}


def fit_kernels(rows: list[dict], train: int) -> dict:
    # Label equality adds a constant semantic prior. It never assigns a negative to absent edges.
    category = [r['item_label'] for r in rows]
    predicate = [r['predicate'] for r in rows]
    def ids(labels):
        vocab = {term:i for i,term in enumerate(sorted(set(labels[:train])))}
        return torch.tensor([vocab.get(term,-1) for term in labels])
    cat,rel = ids(category),ids(predicate)
    boxes = torch.tensor([r['item_box'] for r in rows],dtype=torch.float64)
    shape = (boxes[:,2:]-boxes[:,:2]).clamp_min(1e-4).log()
    geometric = torch.cat(((boxes[:,:2]+boxes[:,2:])/2,shape),dim=1)
    spread = geometric[:train].std(dim=0).clamp_min(1e-6)
    geometric = (geometric-geometric[:train].mean(dim=0))/spread
    geometry = torch.exp(-torch.cdist(geometric,geometric).square()/8)
    geometry += .5*(cat[:,None]==cat)*(cat[:,None]>=0) + .5*(rel[:,None]==rel)
    kernels = {'geometry':geometry}
    for name,features in visual_tensors(rows).items():
        kernels[name] = geometry+(features@features.T).double()/(features.shape[1]/NativeFeatureContract().channels)
    return kernels


def evaluate(train: list[dict], held: list[dict]) -> dict:
    rows = train+held
    fit_count = len(train)
    train_indices,held_indices = torch.arange(fit_count),torch.arange(fit_count,len(rows))
    folds = torch.tensor([int.from_bytes(sha256(case['row']['source_group'].encode()).digest()[:4],'big')%4
                          for case in train])
    pairs = [(train_indices[folds!=i],train_indices[folds==i]) for i in range(4)]
    item = torch.tensor([centre(r['item_box']) for r in rows],dtype=torch.float64)
    subject = torch.tensor([centre(r['subject_box']) for r in rows],dtype=torch.float64)
    foil = torch.tensor([centre(r['foil_box']) for r in held],dtype=torch.float64)
    offset = subject-item
    kernels = fit_kernels(rows,fit_count)
    views = {'nearest_item_centre':{'coordinates':item[held_indices]}}
    for name,gram in kernels.items():
        cv = {alpha:sum((weights(gram,fit,check,alpha)@offset[fit]-offset[check]).square().sum().item()
                        for fit,check in pairs)/fit_count for alpha in ALPHAS}
        best = min(cv,key=cv.get)
        coordinates = item[held_indices]+weights(gram,train_indices,held_indices,best)@offset[train_indices]
        views[name] = {'coordinates':coordinates,'alpha':best,'train_cv_squared_error':cv}
    result = {}
    for name,description in views.items():
        coordinates = description.pop('coordinates')
        true_error = (coordinates-subject[held_indices]).square().sum(1).tolist()
        foil_error = (coordinates-foil).square().sum(1).tolist()
        records = []
        for i,case in enumerate(held):
            margin = foil_error[i]-true_error[i]
            records.append({'id':case['row']['id'],'family':case['row']['source_group'],'panel':case['panel'],
                'predicate':case['predicate'],'estimated_centre':coordinates[i].tolist(),'true_error':true_error[i],
                'foil_error':foil_error[i],'total':1,'correct':.5 if abs(margin)<=1e-10 else float(margin>0)})
        result[name] = description | {'records':records,'accuracy':family_interval(records,'correct','total',SEED,10000),
                        'mean_correct_box_centre_error':sum(true_error)/len(held)}
    for name in views:
        result[name]['accuracy_minus_geometry'] = family_interval([
            rec | {'delta':rec['correct']-control['correct']}
            for rec,control in zip(result[name]['records'],result['geometry']['records'])],
            'delta','total',SEED,10000)
    return result


def run() -> dict:
    DESTINATION.mkdir(parents=True,exist_ok=False)
    held = review_panel()
    rows = json.loads((SOURCE/'selection.json').read_text())['splits']['train']
    train = training_positives(rows,held)
    started = time.monotonic()
    def identity(case):
        return {k:v for k,v in case.items() if k!='row'} | {
            'id':case['row']['id'],'family':case['row']['source_group'],
            'image_sha256':case['row']['provenance']['image_sha256']}
    atomic_json(DESTINATION/'protocol.json',{'train':[identity(r) for r in train],
                 'reviewed':[identity(r) for r in held],
                 'scope':'Predict actor centre from known target object, predicate and frozen visual features. '
                         'Supervised only on recorded positive pairs. The known target box and candidate subjects enter '
                         'this parser diagnostic only. No graph-generation or reconstruction claim follows from it.'})
    result = {'fit_families':len(train),'reviewed_families':len(held),'views':evaluate(train,held),
              'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__ == '__main__':
    torch.set_num_threads(5)
    print(json.dumps({name:{k:v for k,v in view.items() if k!='records'}
                      for name,view in run()['views'].items()},indent=2))

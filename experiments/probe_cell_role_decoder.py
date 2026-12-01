"""Compare instance-bound and actor-marginalized graph fields on the unchanged native tensor."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import re
import time

import numpy as np
import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_relational_compositions import DESTINATION as CONTROLLED
from experiments.prepare_scoped_role_readout import GRID, LOCATION, REGIONS, ROLES
from experiments.probe_contextual_role_replication import DESTINATION as REPLICATION, locked_panel
from experiments.probe_controlled_scoped_role_readout import graph_view
from experiments.probe_tile_sample_scaling import DESTINATION as NATURAL
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import Edge, Node, SceneGraph

DESTINATION = OUTPUT/'cell_role_decoder'
CONTRACT = NativeFeatureContract()
BASE_WIDTH = 112
ROLE_WIDTH = 64
ALPHAS = (.03,.1,.3,1.,3.,10.,30.)
BATCH = 12
ARMS = ('blind','bound')
GRID_POINTS = np.stack(np.meshgrid(np.arange(GRID),np.arange(GRID),indexing='ij'),axis=-1).reshape(-1,2)


@dataclass
class Panel:
    name: str
    rows: list[dict]
    graphs: list[dict]
    foils: dict
    cache: Path
    saved_activations: bool = False


@lru_cache(maxsize=65536)
def slot(key, width):
    number = int.from_bytes(sha256(repr(key).encode()).digest()[:4],'big')
    return (number//2)%width, 1. if number%2==0 else -1.


@lru_cache(maxsize=4096)
def spatial_kernel(center, width):
    if center is None:
        return np.full(CONTRACT.tokens,.2,dtype=np.float32)
    squared = ((GRID_POINTS-np.array(center))**2).sum(1)
    return np.exp(-squared/(2*width**2)).astype(np.float32)


def cell_centers(graph):
    nodes = {node.id:node for node in graph.nodes}
    positions = {}
    used = set()
    for edge in graph.edges:
        if edge.predicate==LOCATION:
            label = nodes[edge.target].label
            if label in REGIONS:
                place = REGIONS.index(label)
                center = (4*(place//3)+1.5,4*(place%3)+1.5)
            else:
                coordinates = re.fullmatch(r'image sixth row ([1-6]), column ([1-6])',label)
                if coordinates is None:
                    raise ValueError(f'Unrecognized human-readable position anchor: {label}')
                center = tuple(2*(int(i)-1)+.5 for i in coordinates.groups())
            if edge.source in positions:
                raise ValueError('A physical node needs one position anchor in this diagnostic')
            positions[edge.source] = center
            used.add(edge.target)
    physical = {key:node for key,node in nodes.items() if key not in used and node.label not in REGIONS}
    return physical,positions


def interaction_fields(actor, position, target, predicate, item, scale, destination):
    center = None if position is None or target is None else tuple((a+b)/2 for a,b in zip(position,target))
    item_kind = (actor.label,predicate,item.label)
    patterns = ((('actor',predicate), spatial_kernel(position,1.65)),
                (('actor_category',*item_kind), spatial_kernel(position,2.6)),
                (('span',predicate), spatial_kernel(center,1.65)),
                (('span_category',*item_kind), spatial_kernel(center,2.6)))
    for key,pattern in patterns:
        add(destination,key,pattern*scale)
    if position is not None and target is not None:
        offset = tuple(round((b-a)/4) for a,b in zip(position,target))
        add(destination,('offset',predicate,offset),spatial_kernel(center,2.6)*scale)
    for attr in actor.attributes:
        add(destination,('actor_attr',predicate,attr),spatial_kernel(position,2.)*scale)


def add(destination, key, value):
    bucket,sign = slot(key,destination.shape[1])
    destination[:,bucket] += sign*value


def exact_fields(canonical):
    graph = SceneGraph.model_validate_json(canonical)
    nodes,positions = cell_centers(graph)
    base = np.zeros((CONTRACT.tokens,BASE_WIDTH),dtype=np.float32)
    bound = np.zeros((CONTRACT.tokens,ROLE_WIDTH),dtype=np.float32)
    blind = np.zeros_like(bound)
    labels = {}
    node_scale = 1/sqrt(max(len(nodes),1))
    for key,node in nodes.items():
        labels.setdefault(node.label,[]).append(key)
        add(base,('inventory',node.label),node_scale*.35)
        for attr in node.attributes:
            add(base,('global_attr',node.label,attr),node_scale*.2)
        for width in (1.65,3.4):
            field = spatial_kernel(positions.get(key),width)*node_scale
            add(base,('local',node.label,width),field)
            for attr in node.attributes:
                add(base,('local_attr',node.label,attr,width),field)
    roles = [edge for edge in graph.edges if edge.predicate in ROLES]
    role_scale = 1/sqrt(max(len(roles),1))
    for edge in roles:
        actor,item = nodes[edge.source],nodes[edge.target]
        position = positions.get(edge.target)
        field = spatial_kernel(position,2.3)*role_scale
        add(base,('predicate_item',edge.predicate,item.label),field)
        add(base,('predicate',edge.predicate),field)
        interaction_fields(actor,positions.get(edge.source),position,edge.predicate,item,role_scale,bound)
        candidates = labels[actor.label]
        for other in candidates:
            interaction_fields(nodes[other],positions.get(other),position,edge.predicate,item,
                               role_scale/len(candidates),blind)
    return torch.from_numpy(np.concatenate((base,blind,bound),axis=1))


def designs(graphs):
    canonical = [canonical_graph_json(SceneGraph.model_validate(graph).symbols_only()) for graph in graphs]
    return torch.stack([exact_fields(code) for code in canonical])


def tensor_for(panel):
    if panel.name.startswith('physical'):
        data = torch.load(panel.cache/'frozen_targets.pt',map_location='cpu',weights_only=True)
        return data['native_full'][[row['target_index'] for row in panel.rows]]
    if panel.saved_activations:
        data = torch.load(panel.cache/'frozen_targets.pt',map_location='cpu',weights_only=True)
        key = {record:i for i,record in enumerate(data['ids'])}
        if data['contract']!=CONTRACT.fingerprint():
            raise ValueError('Held activation cache has a different native encoder contract')
        return data['native_feature_levels'][[key[row['id']] for row in panel.rows]]
    return torch.stack([feature_for(row,panel.cache,CONTRACT).levels for row in panel.rows])


def load_panels():
    scope = json.loads((NATURAL/'protocol.json').read_text())
    train = scope['train']
    primary = scope['transfer']+scope['reviewed']
    primary_foils = {r['id']:f for r,f in zip(scope['reviewed'],scope['foils'],strict=True)}
    replication,_ = locked_panel()
    secondary = replication.transfer+replication.review
    secondary_foils = {r['id']:f.model_dump() for r,f in zip(replication.review,replication.foils,strict=True)}
    panels = [Panel('gqa',primary,[r['graph'] for r in primary],primary_foils,SOURCE),
              Panel('corroborated_transfer',secondary,[r['graph'] for r in secondary],secondary_foils,REPLICATION,True)]
    train_panel = Panel('natural_train',train,[r['graph'] for r in train],{},SOURCE)
    source = json.loads((CONTROLLED/'manifest.json').read_text())['splits']
    synthetic_train,synthetic_test = (source[key] for key in ('train','unseen_codes'))
    graphs = [graph_view(r).model_dump() for r in synthetic_test]
    sibling = {(r['source_group'],r['variant']):g for r,g in zip(synthetic_test,graphs,strict=True)}
    synthetic_foils = {r['id']:sibling[r['source_group'],1-r['variant']] for r in synthetic_test}
    positive = Panel('controlled_train',synthetic_train,[graph_view(r).model_dump() for r in synthetic_train],{},CONTROLLED)
    dev = Panel('controlled',synthetic_test,graphs,synthetic_foils,CONTROLLED)
    return (train_panel,panels),(positive,[dev])


def physical_panels():
    source = OUTPUT/'physical_handover'
    rows = json.loads((source/'analysis_protocol.json').read_text())['rows']
    train,test,train_graphs,test_graphs,foils = [],[],[],[],{}
    families = sorted({row['family'] for row in rows},key=lambda f:sha256(('cell-field-held:'+f).encode()).digest())
    for i,row in enumerate(rows):
        graph = SceneGraph.model_validate_json(row['graph'])
        labels = {n.id:n.label for n in graph.nodes}
        order = next(e for e in graph.edges if e.predicate=='left of')
        location = next(e for e in graph.edges if e.predicate=='located in')
        role = next(e for e in graph.edges if e.predicate=='holding')
        column,line = map(int,re.fullmatch(r'image horizontal band (\d+) of 12, vertical band (\d+) of 4',
                                          labels[location.target]).groups())
        region = 3*((line-1)*3//4)+(column-1)//4
        anchors = [Node(id=f'grid_{a}',label=REGIONS[a]) for a in sorted({3,5,region})]
        placement = [Edge(source=n,predicate=LOCATION,target=f'grid_{a}')
                     for n,a in ((order.source,3),(order.target,5),(location.source,region))]
        boundary = SceneGraph(nodes=[n for n in graph.nodes if n.id!=location.target]+anchors,edges=[role]+placement)
        meta = {'source_group':row['family'],'id':f'physical:{i}','target_index':i,
                'provenance':{'image_sha256':row['sha256']}}
        if row['family'] in families[:8]:
            train.append(meta)
            train_graphs.append(boundary.model_dump())
        else:
            reverse = role.model_copy(update={'source':order.target if role.source==order.source else order.source})
            foils[meta['id']] = SceneGraph(nodes=boundary.nodes,edges=[reverse]+placement).model_dump()
            test.append(meta)
            test_graphs.append(boundary.model_dump())
    return Panel('physical_train',train,train_graphs,{},source),[Panel('physical',test,test_graphs,foils,source)]


def stats_for(tensors, indices):
    mean = torch.zeros_like(tensors[0],dtype=torch.float32,device='cuda')
    squares = torch.zeros(len(CONTRACT.levels),device='cuda',dtype=torch.float64)
    for batch in indices.split(BATCH):
        values = tensors[batch].to(device='cuda',dtype=torch.float32)
        mean += values.sum(0)
        squares += values.square().mean((2,3)).double().sum(0)
    mean /= len(indices)
    var = squares/len(indices)-mean.square().mean((1,2))
    if not (var>0).all():
        raise ValueError('Each exact native level must have positive variation on fitting families')
    return mean,var.float().sqrt()[:,None,None]


def native_batch(tensors, batch, norm):
    mean,scale = norm
    values = tensors[batch].to(device=mean.device,dtype=torch.float32)
    return ((values-mean)/scale).transpose(1,2).reshape(-1,len(CONTRACT.levels)*CONTRACT.channels)


def moment(tensors,x,indices,norm,cell_weights=None):
    width = x.shape[-1]
    gram = torch.zeros((width,width),device='cuda')
    cross = torch.zeros((width,len(CONTRACT.levels)*CONTRACT.channels),device='cuda')
    for batch in indices.split(BATCH):
        fields = x[batch].flatten(0,1)
        y = native_batch(tensors,batch,norm)
        weighted = fields if cell_weights is None else fields*cell_weights[batch].reshape(-1,1)
        gram.addmm_(fields.T,weighted)
        cross.addmm_(weighted.T,y)
    return gram,cross


def regress(gram,cross,alpha):
    scale = gram.diag().mean().clamp_min(1e-9)
    stabilized = gram.double()+alpha*scale*torch.eye(len(gram),device=gram.device,dtype=torch.float64)
    return torch.linalg.solve(stabilized,cross.double()).float()


def prediction(x, weight, base, arm, *, conditional_roles=False):
    output = x[:,:BASE_WIDTH] @ base
    if arm=='base':
        return output
    blind = x[:,BASE_WIDTH:BASE_WIDTH+ROLE_WIDTH]
    bound = x[:,BASE_WIDTH+ROLE_WIDTH:]
    if arm=='blind' or conditional_roles:
        output.addmm_(blind,weight['blind'])
    if arm=='bound':
        output.addmm_(bound-blind if conditional_roles else bound,weight['bound'])
    return output


def fit_weights(tensors,x,fit,calibration=None,chosen=None,role_cell_weights=None,conditional_roles=False):
    blind_slice = slice(BASE_WIDTH,BASE_WIDTH+ROLE_WIDTH)
    if conditional_roles:
        x = torch.cat((x[:,:,:BASE_WIDTH+ROLE_WIDTH],x[:,:,BASE_WIDTH+ROLE_WIDTH:]-x[:,:,blind_slice]),dim=2)
    norm = stats_for(tensors,fit)
    gram,cross = moment(tensors,x,fit,norm)
    base_slice = slice(0,BASE_WIDTH)
    if chosen is None:
        candidates = [regress(gram[base_slice,base_slice],cross[base_slice],a) for a in ALPHAS]
        base_error = torch.zeros(len(candidates),device='cuda',dtype=torch.float64)
        for batch in calibration.split(BATCH):
            fields = x[batch].flatten(0,1)[:,base_slice]
            y = native_batch(tensors,batch,norm)
            for j,w in enumerate(candidates):
                base_error[j] += ((fields@w-y).square().mean(1)).double().sum()
        selected = int(base_error.argmin())
        base = candidates[selected]
        chosen = {'base':{'alpha':ALPHAS[selected],'calibration_error':base_error.tolist()}}
        calibrating = True
    else:
        base = regress(gram[base_slice,base_slice],cross[base_slice],chosen['base']['alpha'])
        calibrating = False
    if role_cell_weights is not None:
        gram,cross = moment(tensors,x,fit,norm,role_cell_weights)
    weights_out = {}
    for i,arm in enumerate(ARMS):
        feature = slice(BASE_WIDTH+i*ROLE_WIDTH,BASE_WIDTH+(i+1)*ROLE_WIDTH)
        correction = cross[feature]-gram[feature,base_slice]@base
        condition_on_blind = conditional_roles and arm=='bound'
        if condition_on_blind:
            correction -= gram[feature,blind_slice]@weights_out['blind']
        alpha_bank = ALPHAS if calibrating else (chosen[arm]['alpha'],)
        solutions = [regress(gram[feature,feature],correction,a) for a in alpha_bank]
        if calibrating:
            dot = torch.zeros(len(solutions),device='cuda',dtype=torch.float64)
            energy = torch.zeros_like(dot)
            for batch in calibration.split(BATCH):
                fields = x[batch].flatten(0,1)
                residual = native_batch(tensors,batch,norm)-fields[:,base_slice]@base
                if condition_on_blind:
                    residual -= fields[:,blind_slice]@weights_out['blind']
                for j,vector in enumerate(solutions):
                    effect = fields[:,feature]@vector
                    dot[j] += (residual*effect).mean(1).double().sum()
                    energy[j] += effect.square().mean(1).double().sum()
            amplitudes = (dot/energy.clamp_min(1e-12)).clamp(0.,1.)
            gains = 2*amplitudes*dot-amplitudes.square()*energy
            best = int(gains.argmax())
            chosen[arm] = {'alpha':alpha_bank[best],'amplitude':float(amplitudes[best]),'calibration_gain':gains.tolist()}
        else:
            best = 0
        weights_out[arm] = solutions[best]*chosen[arm]['amplitude']
    return norm,base,weights_out,chosen


def measure(panel,norm,base,model,score_norm=None,*,conditional_roles=False):
    x = designs(panel.graphs).to('cuda')
    y = tensor_for(panel)
    positions = [i for i,r in enumerate(panel.rows) if r['id'] in panel.foils]
    alternate = designs([panel.foils[panel.rows[i]['id']] for i in positions]).to('cuda')
    boundary_error = (x[positions,:,:BASE_WIDTH+ROLE_WIDTH]-alternate[:,:,:BASE_WIDTH+ROLE_WIDTH]).abs().max().item()
    if boundary_error>2e-6:
        raise ValueError(f'{panel.name}: actor reassignment changes actor-blind inputs by {boundary_error}')
    score_norm = norm if score_norm is None else score_norm
    scale = (norm[1]/score_norm[1]).flatten().repeat_interleave(CONTRACT.channels)
    shift = ((norm[0]-score_norm[0])/score_norm[1]).transpose(0,1).reshape(CONTRACT.tokens,-1)

    def in_score_space(output):
        return (output.reshape(-1,CONTRACT.tokens,output.shape[-1])*scale+shift).flatten(0,1)

    records = []
    for batch in torch.arange(len(y)).split(BATCH):
        target = native_batch(y,batch,score_norm)
        features = x[batch].flatten(0,1)
        losses = {arm:(in_score_space(prediction(features,model,base,arm,conditional_roles=conditional_roles))-target).square()
                  .reshape(len(batch),CONTRACT.tokens,-1).mean((1,2)).tolist() for arm in ('base',*ARMS)}
        baseline = target.square().reshape(len(batch),CONTRACT.tokens,-1).mean((1,2)).tolist()
        for j,k in enumerate(batch.tolist()):
            row = panel.rows[k]
            scores = {key:value[j] for key,value in losses.items()}
            records.append({'id':row['id'],'family':row['source_group'],'baseline':baseline[j],'errors':scores,
                            'bound_minus_blind':scores['blind']-scores['bound'],
                            'bound_minus_base':scores['base']-scores['bound']})
    reviews = []
    for j,i in enumerate(positions):
        target = native_batch(y,torch.tensor([i]),score_norm)
        actual = in_score_space(prediction(x[i],model,base,'bound',conditional_roles=conditional_roles))
        wrong = in_score_space(prediction(alternate[j],model,base,'bound',conditional_roles=conditional_roles))
        delta = (wrong-actual).double()
        margin = float((delta*(delta+2*(actual-target).double())).mean())
        levels = (delta*(delta+2*(actual-target).double())).reshape(CONTRACT.tokens,len(CONTRACT.levels),-1).mean((0,2))
        reviews.append({'id':panel.rows[i]['id'],'family':panel.rows[i]['source_group'],'margin':margin,
                        'margin_by_native_level':levels.tolist(),'total':1,
                        'correct':.5 if abs(margin)<1e-10 else float(margin>0)})
    # Natural foil cases are a distinct panel. Both whole held panels with exact foils score all rows.
    transfer = [r for r in records if r['id'] not in panel.foils] if len(positions)!=len(records) else records
    denominator = sum(r['baseline'] for r in transfer)
    return {'fve':{name:1-sum(r['errors'][name] for r in transfer)/denominator for name in ('base',*ARMS)},
            'contrasts':{name:family_interval(transfer,name,'baseline',SEED,10000)
                         for name in ('bound_minus_blind','bound_minus_base')},
            'role_accuracy':family_interval(reviews,'correct','total',SEED,10000),
            'transfer':len(transfer),'reviewed':len(reviews),'max_blind_foil_design_delta':boundary_error,
            'records':records,'role_records':reviews}


def study(training,held,destination=DESTINATION,role_cell_weights=None,*,conditional_roles=False):
    train_families = {r['source_group'] for r in training.rows}
    train_photos = {r['provenance']['image_sha256'] for r in training.rows}
    for panel in held:
        if (train_families & {r['source_group'] for r in panel.rows}
                or train_photos & {r['provenance']['image_sha256'] for r in panel.rows}):
            raise ValueError(f'{panel.name} appears in the fitting data')
    x = designs(training.graphs).to('cuda')
    y = tensor_for(training)
    if role_cell_weights is not None:
        if (role_cell_weights.shape!=x.shape[:2] or not torch.isfinite(role_cell_weights).all()
                or not (role_cell_weights>0).all()):
            raise ValueError('Role supervision requires one positive finite weight for each native cell')
        role_cell_weights = role_cell_weights.to(device=x.device,dtype=x.dtype)
    order = sorted(train_families,key=lambda f:sha256(('cell-field-calibration:'+f).encode()).digest())
    marked = set(order[:max(2,len(order)//6)])
    calibration = torch.tensor([i for i,r in enumerate(training.rows) if r['source_group'] in marked])
    fit = torch.tensor([i for i,r in enumerate(training.rows) if r['source_group'] not in marked])
    atomic_json(destination/f'{training.name}_split.json',{'fitting_families':sorted(train_families-marked),
        'calibration_families':sorted(marked),'training_ids':[r['id'] for r in training.rows],
        'held_ids':{panel.name:[r['id'] for r in panel.rows] for panel in held}})
    _,_,_,chosen = fit_weights(y,x,fit,calibration=calibration,role_cell_weights=role_cell_weights,
                               conditional_roles=conditional_roles)
    norm,base,model,chosen = fit_weights(y,x,torch.arange(len(y)),chosen=chosen,role_cell_weights=role_cell_weights,
                                      conditional_roles=conditional_roles)
    torch.save({'norm':tuple(t.cpu() for t in norm),'base':base.cpu(),'weights':{a:v.cpu() for a,v in model.items()},
                'choices':chosen,'native_contract':CONTRACT.fingerprint(),'conditional_roles':conditional_roles},
               destination/f'{training.name}_weights.pt')
    result = {panel.name:measure(panel,norm,base,model,conditional_roles=conditional_roles) for panel in held}
    return {'fit_families':len(train_families),'calibration_rows':len(calibration),'choices':chosen,'panels':result}


def run():
    DESTINATION.mkdir(exist_ok=False)
    started = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {'native_contract':CONTRACT.fingerprint(),'shape':[len(CONTRACT.levels),CONTRACT.tokens,CONTRACT.channels],
              'scope':'A fixed, graph-only field at each native output cell. Common base provides location, inventory, '
                      'and item/predicate. The two equal-width residual branches place the exact same descriptors '
                      'at the declared actor or average them over same-label people. Regularization and amplitude, '
                      'including zero, are selected on fitting families only. The physical diagnostic maps its '
                      'two left/right station relations to fixed thirds and its existing symbolic item grid to thirds.'}
    natural,controlled = load_panels()
    for key,experiment in (('controlled',controlled),('natural',natural),('physical',physical_panels())):
        print(f'Fitting {key}',flush=True)
        atomic_json(DESTINATION/'state.json',{'stage':'fitting','scope':key})
        result[key] = study(*experiment)
        atomic_json(DESTINATION/f'{key}_result.json',result[key])
    result['seconds'] = time.monotonic()-started
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({name:{k:{'fve':v['fve'],'contrasts':v['contrasts'],'actor_accuracy':v['role_accuracy']}
                           for k,v in result[name]['panels'].items()} for name in ('controlled','natural','physical')},indent=2))

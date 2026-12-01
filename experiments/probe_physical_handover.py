"""Use matched physical handoff frames to test frozen image activation and graph decoding."""
from collections import defaultdict
import json
from pathlib import Path
import time

from PIL import Image
import torch

from experiments.calibrate_relational_target import SEED
from experiments.prepare_physical_handover import CROP_HEIGHT, DESTINATION
from experiments.prepare_scoped_role_readout import GRID, SITE
from experiments.probe_contextual_role_target import PROMPT, final_prefill
from experiments.probe_psg_spatial_factors import errors, graph_kernel, residual_gram, weights
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import family_interval
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import Edge, Node, SceneGraph

RIDGE = 1.
SIDES = ('left','right')
OBJECT_NAMES = {'plushtoy':'plush toy','cardboard':'cardboard board','laptop':'laptop'}
STATES = ('before','after')


def graph_for(item, holder, object_position):
    column,row = object_position
    nodes = [Node(id='left',label='person'),Node(id='right',label='person'),Node(id='item',label=OBJECT_NAMES[item]),
             Node(id='column',label=f'image horizontal band {column+1} of 12, vertical band {row+1} of 4')]
    return SceneGraph(nodes=nodes,edges=[Edge(source='left',predicate='left of',target='right'),
        Edge(source='item',predicate='located in',target='column'),Edge(source=holder,predicate='holding',target='item')])


def symbol_views(graph):
    nodes = {n.id:n.label for n in graph.nodes}
    actor_order = next(e for e in graph.edges if e.predicate=='left of')
    role = next(e for e in graph.edges if e.predicate=='holding')
    column = next(e for e in graph.edges if e.predicate=='located in')
    item = nodes[role.target]
    side = 'left' if role.source==actor_order.source else 'right'
    position = nodes[column.target]
    inventory = {('category',item):1.}
    location = inventory | {('item column',position):1.,('item in column',item,position):1.}
    # The actor-blind interaction has an identical fact for every state of this declared scene scope.
    unbound = location | {('held item',item):1.,('held item column',position):1.}
    bound = unbound | {('holder side',side):1.,('holder item',side,item):1.,('holder and item column',side,position):1.}
    return {'inventory':inventory,'location':location,'actor_blind':unbound,'bound':bound}


def locked_clips():
    protocol = json.loads((DESTINATION/'preparation.json').read_text())
    adjudication = json.loads((DESTINATION/'visual_decisions.json').read_text())
    decisions = adjudication['reviews']
    key = lambda r: f'{r["direction"]}_{r["object"]}'
    clips = protocol['candidate_clips']
    if set(decisions)!={key(r) for r in clips}:
        raise ValueError('Every candidate handover clip requires an independent grip review')
    blocks = defaultdict(list)
    for clip in clips:
        decision = decisions[key(clip)]
        if decision['status']=='accepted':
            positions = decision['object_positions']
            if (decision['giver_side'] not in SIDES or len(positions)!=2
                    or any(not (0<=x<12 and 0<=y<4) for x,y in positions)):
                raise ValueError('Accepted clips require a visible holder and two object positions')
            blocks[clip['block']].append(clip | decision)
    selected = []
    for block in blocks.values():
        if len(block)==2 and {r['giver_side'] for r in block}==set(SIDES) and len({r['camera'] for r in block})==1:
            selected.extend(block)
    if len({r['family'] for r in selected})<4:
        raise ValueError('The physical pilot needs at least four independent participant pairs with both directions')
    return selected


def rows_for(clips):
    rows = []
    for clip in clips:
        before = clip['giver_side']
        after = SIDES[1-SIDES.index(before)]
        views = zip(clip['images'][::3],STATES,(before,after),clip['object_positions'],strict=True)
        for image,state,holder,position in views:
            graph = graph_for(clip['object'],holder,position)
            canonical = canonical_graph_json(graph)
            if symbol_views(SceneGraph.model_validate_json(canonical))!=symbol_views(graph):
                raise ValueError('Graph-derived decoder inputs changed under canonical serialization')
            rows.append(image | {'family':clip['family'],'clip':Path(clip['path']).stem,'state':state,
                'holder':holder,'object_position':position,'graph':canonical,'block':clip['block']})
    by_hash = defaultdict(set)
    for row in rows:
        by_hash[row['sha256']].add(row['family'])
    if any(len(families)>1 for families in by_hash.values()):
        raise ValueError('The same pixels appear in multiple participant families')
    return rows


@torch.inference_mode()
def extract(rows, state_path=DESTINATION/'state.json'):
    contract = NativeFeatureContract()
    settings = json.loads(SETTINGS.read_text())
    controller = LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                              local_model_path=settings['local_model_path'])
    targets = defaultdict(list)
    for index,row in enumerate(rows):
        path = Path(row['path'])
        if image_sha256(path)!=row['sha256']:
            raise ValueError(f'Changed handover frame: {path}')
        with Image.open(path) as img:
            if img.size!=(1920,CROP_HEIGHT):
                raise ValueError('Expected the common phase-label-excluding frame crop')
            rgb = torch.tensor(list(img.resize((32,16),Image.Resampling.BOX).getdata()),dtype=torch.float32)/255.
        record = extract_native_features(controller,path,contract)
        targets['native_full'].append(record.levels)
        targets['contextual_prefill'].append(final_prefill(controller,record)[None])
        targets['native_final_mean'].append(record.levels[0].float().mean(0,keepdim=True))
        targets['native_fixed_cell'].append(record.levels[0,SITE[0]*GRID+SITE[1]].float()[None])
        targets['coarse_rgb'].append(rgb.flatten()[None])
        targets['object_grid_geometry'].append(torch.tensor(row['object_position'],dtype=torch.float32)[None])
        if index%8==0 or index+1==len(rows):
            atomic_json(state_path,{'stage':'extracting','done':index+1,'total':len(rows)})
    return {name:torch.stack(values) for name,values in targets.items()}


def grams(values):
    return torch.stack([residual_gram(level.flatten(1)) for level in values.unbind(1)])


def normalized_gram(channels,train):
    subset = channels[:,train][:,:,train]
    scale = subset.diagonal(dim1=1,dim2=2).mean(1)-subset.mean((1,2))
    return (channels/scale.clamp_min(1e-9)[:,None,None]).mean(0)


def squared_distance(gram,a,b):
    return max(0.,float(gram[a,a]+gram[b,b]-2*gram[a,b]))


def paired_records(rows, held, train, target):
    sign = lambda i: 1 if rows[i]['holder']=='right' else -1
    pos = [i for i in train.tolist() if sign(i)>0]
    neg = [i for i in train.tolist() if sign(i)<0]
    direction = target[:,pos].mean(1)-target[:,neg].mean(1)
    results = []
    for a,b,c,d in held.reshape(-1,4).tolist():
        if rows[a]['block']!=rows[d]['block'] or sign(a)!=sign(d) or sign(b)!=sign(c):
            raise ValueError('Physical block must have the same participants and reciprocal holders')
        repeat = (squared_distance(target,a,d)+squared_distance(target,b,c))/2
        margins = [float(direction[y]-direction[x])*sign(y) for x,y in ((a,b),(c,d))]
        for (x,y),margin in zip(((a,b),(c,d)),margins,strict=True):
            switch = squared_distance(target,x,y)
            px,py = (rows[i]['object_position'][0] for i in (x,y))
            results.append({'family':rows[x]['family'],'clip':rows[x]['clip'],'switch':switch,'repeat':repeat,
                'switch_excess':switch-repeat,'transfer_margin':margin,'correct':.5 if margin==0 else float(margin>0),
                'both_reciprocal_directions_correct':float(all(m>0 for m in margins)),
                'same_object_column':px//4==py//4,'total':1})
    return results


def compare(rows, values):
    channels = grams(values)
    views = [symbol_views(SceneGraph.model_validate_json(r['graph'])) for r in rows]
    names = ('inventory','location','actor_blind','bound')
    records, paired = [],[]
    for family in sorted({r['family'] for r in rows}):
        train = torch.tensor([i for i,r in enumerate(rows) if r['family']!=family])
        held = torch.tensor([i for i,r in enumerate(rows) if r['family']==family])
        target = normalized_gram(channels,train)
        paired.extend(paired_records(rows,held,train,target))
        mean = torch.full((len(held),len(train)),1/len(train),dtype=torch.float64)
        baseline = errors(mean,target,train,held)
        order = [*train.tolist(),*held.tolist()]
        fit_rows,held_rows = torch.arange(len(train)),torch.arange(len(train),len(order))
        by_view = {}
        for name in names:
            kernel = graph_kernel([views[i][name] for i in train],[views[i][name] for i in held])
            by_view[name] = errors(weights(kernel,fit_rows,held_rows,RIDGE),target,train,held)
        for j,i in enumerate(held.tolist()):
            row = rows[i]
            losses = {name:float(by_view[name][j]) for name in names}
            records.append({'family':family,'clip':row['clip'],'state':row['state'],'baseline':float(baseline[j]),
                'errors':losses,'bound_minus_location':losses['location']-losses['bound'],
                'bound_minus_actor_blind':losses['actor_blind']-losses['bound']})
    def summary_quartets(records):
        return {name:family_interval(records,name,'total',SEED,10000)
                for name in ('switch_excess','correct','both_reciprocal_directions_correct')}
    energy = sum(r['baseline'] for r in records)
    return {'fve':{name:1-sum(r['errors'][name] for r in records)/energy for name in names},
        'contrasts':{name:family_interval(records,name,'baseline',SEED,10000)
                     for name in ('bound_minus_location','bound_minus_actor_blind')},
        'physical_pairs':summary_quartets(paired),
        'same_object_column_pairs':summary_quartets([r for r in paired if r['same_object_column']]),
        'pair_records':paired,'graph_records':records}


def run():
    if (DESTINATION/'result.json').exists():
        raise FileExistsError('Retain the original physical handover results')
    started = time.monotonic()
    clips = locked_clips()
    rows = rows_for(clips)
    protocol = {'rows':rows,'contextual_prompt':PROMPT,'fixed_col_ridge':RIDGE,
        'scope':'Each accepted block contains opposite handover directions and a fixed camera. Whole participant pairs '
                'are held out in turn. Readouts see graph symbols only. Only the visually clear outer frames are scored. '
                'Same-holder controls come from reciprocal clips in opposite temporal phases, with the same two people, '
                'camera and item. The signed direction is fitted on other pairs. Coarse RGB and manually marked item '
                'positions gauge how much plain image geometry predicts. The graph receives a readable 12 by 4 grid symbol.'}
    atomic_json(DESTINATION/'analysis_protocol.json',protocol)
    targets = extract(rows)
    torch.cuda.empty_cache()
    torch.save(targets,DESTINATION/'frozen_targets.pt')
    results = {}
    for name,values in targets.items():
        atomic_json(DESTINATION/'state.json',{'stage':'comparing','target':name})
        results[name] = compare(rows,values)
        atomic_json(DESTINATION/f'{name}_result.json',results[name])
    output = {'targets':results,'family_count':len({r['family'] for r in clips}),
        'clip_count':len(clips),'seconds':time.monotonic()-started,'scope':protocol['scope']}
    atomic_json(DESTINATION/'result.json',output)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return output


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({name:{key:value[key] for key in ('fve','contrasts','physical_pairs','same_object_column_pairs')}
                      for name,value in result['targets'].items()},indent=2))

"""Reconstruct frozen visual activations from supplied What's Up spatial graphs."""
from collections import Counter, defaultdict
import hashlib
import json
import random
import re
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps
import torch

from experiments.calibrate_relational_target import OUTPUT, SEED
from experiments.probe_psg_spatial_factors import errors, graph_kernel, weights
from experiments.probe_vision_encoder_transfer import MODELS, collect
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import family_interval
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import Edge, Node, SceneGraph

OUT = OUTPUT/'whatsup_spatial'
SOURCE = OUT/'source'
PATTERN = re.compile(
    r'controlled_(images|clevr)_(.+?)_(left_of|right_of|in-front_of|behind|under|on)_(.+?)\.jpeg'
)
SOURCE_NAMES = {'images':'controlled_images_dataset','clevr':'controlled_clevr_dataset'}
RELATIONS = {'images':('left_of','right_of','on','under'),
             'clevr':('left_of','right_of','in-front_of','behind')}
DESCRIPTION = {'left_of':'to the left of','right_of':'to the right of',
               'on':'on','under':'under','in-front_of':'in front of','behind':'behind'}
BRANCHES = ('inventory','unbound_predicate','bound_edge')
RECIPROCAL = dict(zip(RELATIONS['clevr'],('right_of','left_of','behind','in-front_of'),strict=True))
ALPHA = .3
FOLDS = 5


def graph(mover: str, anchor: str, predicate: str) -> SceneGraph:
    return SceneGraph(nodes=[Node(id='n1',label=mover),Node(id='n2',label=anchor)],
                      edges=[Edge(source='n1',target='n2',predicate=predicate)])


def reciprocal_graph(mover: str, anchor: str, predicate: str) -> SceneGraph:
    g = graph(mover,anchor,predicate)
    g.edges.append(Edge(source='n2',target='n1',predicate=RECIPROCAL[predicate]))
    return SceneGraph.model_validate(g.model_dump())


def fold_map(rows: list[dict], key: str) -> dict[str,int]:
    groups = Counter(r[key] for r in rows)
    order = sorted(groups)
    random.Random(SEED).shuffle(order)
    order.sort(key=groups.get,reverse=True)
    totals = [0]*FOLDS
    result = {}
    for group in order:
        fold = min(range(FOLDS),key=totals.__getitem__)
        totals[fold] += groups[group]
        result[group] = fold
    return result


def prepare() -> list[dict]:
    pixels = OUT/'pixels'
    pixels.mkdir(exist_ok=True)
    source = {}
    for subset,name in SOURCE_NAMES.items():
        records = json.loads((SOURCE/f'{name}.json').read_text())
        source.update({f"controlled_{subset}_{Path(r['image_path']).name}":(subset,r['caption_options'])
                       for r in records})
    mirror = {}
    with (SOURCE/'examples.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            if r['original_file_name'] in SOURCE_NAMES.values():
                name = r['image_file_name']
                if name in mirror:
                    raise ValueError(f'Duplicate photo record {name}')
                mirror[name] = r
    if len(source)!=820 or set(source)!=set(mirror):
        raise ValueError('Official and mirrored photo label inventories differ')

    rows = []
    with ZipFile(SOURCE/'images.zip') as archive:
        for name,(subset,captions) in sorted(source.items()):
            match = PATTERN.fullmatch(name)
            mirrored = mirror[name]
            if not match or mirrored['original_file_name']!=SOURCE_NAMES[subset]:
                raise ValueError(f'Photo naming disagrees with subset {name}')
            if captions!=mirrored['positive_caption']+mirrored['negative_caption']:
                raise ValueError(f'Official caption options disagree with mirror {name}')
            _,mover,predicate,anchor = match.groups()
            if f' {DESCRIPTION[predicate]} ' not in captions[0]:
                raise ValueError(f'Official correct caption disagrees with filename predicate {name}')
            data = archive.read(name)
            (pixels/name).write_bytes(data)
            family = '|'.join(sorted((mover,anchor)))
            rows.append({'name':name,'subset':subset,'moving_label':mover,'anchor_label':anchor,
                         'predicate':predicate,'family':family,'sha256':hashlib.sha256(data).hexdigest(),
                         'graph':graph(mover,anchor,predicate).model_dump()})
    if len({r['sha256'] for r in rows})!=len(rows):
        raise ValueError('Image byte duplication would invalidate the fold assignment')
    families = defaultdict(list)
    for r in rows:
        families[r['subset'],r['family']].append(r)
    for (subset,family),group in families.items():
        if sorted(r['predicate'] for r in group)!=sorted(RELATIONS[subset]):
            raise ValueError(f'The four source relations are not all represented in {family}')
        if len({(r['moving_label'],r['anchor_label']) for r in group})!=1:
            raise ValueError(f'Moving/reference roles are not constant across {family}')
    for subset in RELATIONS:
        group = [r for r in rows if r['subset']==subset]
        for key in ('family','moving_label'):
            folds = fold_map(group,key)
            for r in group:
                r[f'{key}_fold'] = folds[r[key]]
    atomic_json(OUT/'protocol.json',{
        'official_repo_revision':'7c1f2550eace32e7b8c77de5a792347c402960d1',
        'image_mirror_revision':'8afe656a863425069ac8d0da6aa8fbd1b000fe67',
        'source_sha256':{p.name:image_sha256(p) for p in sorted(SOURCE.iterdir())},
        'models':{'qwen_native':NativeFeatureContract().__dict__,'dinov3_small':MODELS['dinov3_small']},
        'folds':FOLDS,'seed':SEED,'alpha':ALPHA,'branches':BRANCHES,'rows':rows,
        'design':'Class-inventory symmetric baseline, inventory plus unbound predicate, and additive '
                 'directed label-predicate factors. Branches fitted independently. Pair fixed effects '
                 'are not fitted. No pixel, box, or identity input to a graph readout. Nested '
                 'capture quartet preserved within each split. Moving category is additionally held '
                 'out as a mover under the stricter partition. Four-way graph MSE rankings on the '
                 'same target and paired tests of left/right or support/depth within each subset. '
                 'The 8x8 RGB target is a separate control. Captures entail physical movement, and '
                 'box coordinates and camera registration are not supplied or certified.'})
    return rows


@torch.inference_mode()
def qwen_targets(rows: list[dict]) -> torch.Tensor:
    contract = NativeFeatureContract()
    settings = json.loads(SETTINGS.read_text())
    controller = LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                               local_model_path=settings['local_model_path'])
    dtype = controller.model.dtype
    values = torch.empty((len(rows),len(contract.levels),contract.tokens,contract.channels),dtype=dtype)
    for i,r in enumerate(rows):
        path = OUT/'pixels'/r['name']
        native = extract_native_features(controller,path,contract)
        if native.image_sha256!=r['sha256'] or native.levels.dtype!=dtype:
            raise ValueError(f'Frozen visual input changed at {r["name"]}')
        values[i] = native.levels
        if i in (0,len(rows)//2):
            repeat = extract_native_features(controller,path,contract)
            if not torch.equal(native.levels,repeat.levels):
                raise ValueError(f'Identical frozen inputs produce different bytes at {r["name"]}')
        if i%20==0 or i==len(rows)-1:
            atomic_json(OUT/'state.json',{'stage':'qwen_native','done':i+1,'total':len(rows)})
    path = OUT/'qwen_native.pt'
    torch.save({'sha256':[r['sha256'] for r in rows],'targets':values,
                'contract':contract.fingerprint()},path)
    atomic_json(OUT/'qwen_native_extraction.json',{'sha256':image_sha256(path),'shape':list(values.shape)})
    return values


def rgb_targets(rows: list[dict]) -> torch.Tensor:
    vectors = []
    for r in rows:
        with Image.open(OUT/'pixels'/r['name']) as src:
            view = ImageOps.pad(src.convert('RGB'),(384,384),Image.Resampling.BICUBIC,(127,127,127))
            view = view.resize((8,8),resample=Image.Resampling.BOX)
            vectors.append(torch.tensor(list(view.get_flattened_data()),dtype=torch.float32)/255)
    return torch.stack(vectors)


def gram(target: torch.Tensor) -> torch.Tensor:
    values = target.flatten(1)
    kernel = torch.zeros((len(values),len(values)),device='cuda',dtype=torch.float64)
    for start in range(0,values.shape[1],16384):
        chunk = values[:,start:start+16384].to(device='cuda',dtype=torch.float32).contiguous()
        kernel.add_(chunk@chunk.T)
    return kernel.cpu()/values.shape[1]


def symbols(g: SceneGraph, branch: str) -> dict:
    labels = {n.id:n.label for n in g.nodes}
    result = {('object',label):count for label,count in Counter(labels.values()).items()}
    if branch=='inventory':
        return result
    for edge in g.edges:
        result['predicate',edge.predicate] = 1
        if branch=='bound_edge':
            result['source',labels[edge.source],edge.predicate] = 1
            result['target',labels[edge.target],edge.predicate] = 1
        if branch=='symmetric_endpoint':
            result['endpoint',labels[edge.source],edge.predicate] = 1
            result['endpoint',labels[edge.target],edge.predicate] = 1
    return result


def score(rows: list[dict], target: torch.Tensor, split: str, subset: str,
          graph_for=graph, branches=BRANCHES) -> dict:
    relations = RELATIONS[subset]
    choices = [graph_for(r['moving_label'],r['anchor_label'],p) for r in rows for p in relations]
    examples = [choices[4*i+relations.index(r['predicate'])] for i,r in enumerate(rows)]
    graphs = {b:graph_kernel([symbols(g,b) for g in examples+choices],[]) for b in branches}
    records = []
    for fold in range(FOLDS):
        fit = torch.tensor([i for i,r in enumerate(rows) if r[f'{split}_fold']!=fold])
        held = torch.tensor([i for i,r in enumerate(rows) if r[f'{split}_fold']==fold])
        queries = len(rows)+4*held[:,None]+torch.arange(4)
        repeated = held.repeat_interleave(4)
        baseline = errors(torch.full((len(held),len(fit)),1/len(fit),dtype=torch.float64),
                          target,fit,held)
        losses = {branch:errors(weights(kernel,fit,queries.flatten(),ALPHA),target,fit,repeated).reshape(-1,4)
                  for branch,kernel in graphs.items()}
        for j,i in enumerate(held.tolist()):
            r = rows[i]
            correct = relations.index(r['predicate'])
            partner = correct^1
            ranking = {}
            for branch,loss in losses.items():
                options = loss[j].tolist()
                eps = max(abs(options[correct])*1e-7,1e-10)
                ranking[branch] = {
                    'mse':options[correct],'candidate_mse':dict(zip(relations,options,strict=True)),
                    'top1':int(all(options[correct]+eps<value for k,value in enumerate(options) if k!=correct)),
                    'head_to_head':int(options[correct]+eps<options[partner]),
                    'head_to_head_tie':int(abs(options[correct]-options[partner])<=eps)}
            records.append({'family':r['family'],'name':r['name'],'predicate':r['predicate'],
                            'baseline':float(baseline[j]),'fold':fold,'branches':ranking})
    panels = {'all':records,'left_right':[r for r in records if r['predicate'] in relations[:2]],
              'depth_or_support':[r for r in records if r['predicate'] in relations[2:]]}
    summary = {}
    for panel,group in panels.items():
        items = {}
        for branch in branches:
            obs = [{'family':r['family'],'baseline':r['baseline'],
                    'fve':r['baseline']-r['branches'][branch]['mse'],
                    'vs_inventory':r['branches']['inventory']['mse']-r['branches'][branch]['mse'],
                    'vs_unbound':r['branches']['unbound_predicate']['mse']-r['branches'][branch]['mse'],
                    'top1':r['branches'][branch]['top1'],'head_to_head':r['branches'][branch]['head_to_head'],
                    'tie':r['branches'][branch]['head_to_head_tie']} for r in group]
            items[branch] = {k:family_interval(obs,k,'baseline',SEED,5000)
                             for k in ('fve','vs_inventory','vs_unbound')}
            if 'symmetric_endpoint' in branches:
                for a,r in zip(obs,group,strict=True):
                    a['vs_symmetric'] = r['branches']['symmetric_endpoint']['mse']-r['branches'][branch]['mse']
                items[branch]['vs_symmetric'] = family_interval(obs,'vs_symmetric','baseline',SEED,5000)
            items[branch] |= {k:sum(r[k] for r in obs) for k in ('top1','head_to_head','tie')}
        summary[panel] = {'photos':len(group),'branches':items}
    return {'summary':summary,'per_photo':records}


def compare(rows: list[dict], target: torch.Tensor, name: str) -> None:
    result = {}
    for subset in RELATIONS:
        indices = [i for i,r in enumerate(rows) if r['subset']==subset]
        kernel = gram(target[indices])
        group = [rows[i] for i in indices]
        result[subset] = {split:score(group,kernel,split,subset) for split in ('family','moving_label')}
    atomic_json(OUT/f'{name}_scores.json',result)


def compare_reciprocal() -> None:
    protocol_path = OUT/'protocol.json'
    rows = json.loads(protocol_path.read_text())['rows']
    indices = [i for i,r in enumerate(rows) if r['subset']=='clevr']
    held = [rows[i] for i in indices]
    branches = (*BRANCHES,'symmetric_endpoint')
    atomic_json(OUT/'reciprocal_protocol.json',{
        'parent_protocol_sha256':image_sha256(protocol_path),'source_sha256':image_sha256(Path(__file__)),
        'branches':branches,'relations':RECIPROCAL,
        'scope':'Tabletop captures only. Add both inverse statements to every graph. A reversed '
                'assignment preserves the predicate counts and all category-predicate co-occurrences. '
                'Compare held direction accuracy and FVE to a role-blind endpoint factorization. '
                'This is a follow-up after inspecting the primary Qwen and RGB outcomes.'})
    for r in held:
        p = r['predicate']
        actual = reciprocal_graph(r['moving_label'],r['anchor_label'],p)
        foil = reciprocal_graph(r['moving_label'],r['anchor_label'],RECIPROCAL[p])
        for branch in ('inventory','unbound_predicate','symmetric_endpoint'):
            if symbols(actual,branch)!=symbols(foil,branch):
                raise ValueError(f'Reciprocal foil leaked direction into {branch}')
        if symbols(actual,'bound_edge')==symbols(foil,'bound_edge'):
            raise ValueError('Reciprocal foil lost direction')
    bank = {'qwen_native_full':OUT/'qwen_native.pt',
            'dinov3_small_full':OUT/'dinov3_small/patch_targets.pt','rgb8':None}
    for name,path in bank.items():
        if path is None:
            target = rgb_targets(held)
        else:
            payload = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            if payload['sha256']!=[r['sha256'] for r in rows]:
                raise ValueError(f'Target cache order differs in {path}')
            target = payload['targets'][indices]
        kernel = gram(target)
        result = {split:score(held,kernel,split,'clevr',reciprocal_graph,branches)
                  for split in ('family','moving_label')}
        atomic_json(OUT/f'{name}_reciprocal_scores.json',result)


def run() -> None:
    rows = prepare()
    compare(rows,rgb_targets(rows),'rgb8')
    native = qwen_targets(rows)
    torch.cuda.empty_cache()
    compare(rows,native,'qwen_native_full')
    compare(rows,native.float().mean(2),'qwen_native_pooled')
    del native
    registry = {r['sha256']:OUT/'pixels'/r['name'] for r in rows}
    destination = OUT/'dinov3_small'
    destination.mkdir()
    patches = collect(MODELS['dinov3_small'],registry,destination)
    values = torch.stack([patches[r['sha256']] for r in rows])
    del patches
    compare(rows,values,'dinov3_small_full')
    compare(rows,values.float().mean(1),'dinov3_small_pooled')
    atomic_json(OUT/'state.json',{'stage':'completed','photos':len(rows),'families':205})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

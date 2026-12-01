from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import random
from PIL import Image, ImageDraw
from .image_data import atomic_json, image_sha256
from .latent_graph_lm import registered_coco_pixels
from .schema import Edge, Node, SceneGraph


CONTROLLED_COLORS = {'red': '#d33237', 'blue': '#2858c9', 'green': '#24903f', 'yellow': '#d8b322'}
CONTROLLED_PREDICATES = ('left of', 'right of', 'above', 'below', 'wearing', 'holding')


def _rank(seed: int, name: str) -> str:
    return hashlib.sha256(f'{seed}:{name}'.encode()).hexdigest()


def _balanced(families: dict[str, list[dict]], count: int, seed: int) -> list[str]:
    buckets: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for family,rows in families.items():
        buckets[tuple(sorted({row['provenance']['dataset'] for row in rows}))].append(family)
    for bucket in buckets.values():
        bucket.sort(key=lambda family: _rank(seed, family))
    names=sorted(buckets);result=[];offset=0
    while len(result)<count:
        added=False
        for name in names:
            if offset<len(buckets[name]) and len(result)<count:
                result.append(buckets[name][offset]);added=True
        if not added:
            raise ValueError(f'Only {len(result)} eligible distinct families for requested cohort {count}')
        offset+=1
    return result


def previously_inspected_families(runs: Path, excluded: Path) -> set[str]:
    result: set[str] = set()
    def visit(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key in {'source_group','family'} and isinstance(item,str) and item.startswith('external-family:'):
                    result.add(item)
                else:
                    visit(item)
        elif isinstance(value,list):
            for item in value:visit(item)
    for path in runs.glob('*/selection.json'):
        if path.parent!=excluded and path.stat().st_size<100_000_000:
            visit(json.loads(path.read_text()))
    return result


def prepare_reset_selection(settings: dict) -> dict:
    output=Path(settings['output_dir']);output.mkdir(parents=True,exist_ok=True)
    root=Path(settings['data_dir']);registry=json.loads((root/'families.json').read_text())
    identity={'seed':settings['seed'],'sources':['gqa','psg'],
        'max_training_families':max(settings['train_family_candidates']),
        'development_families':settings['development_families'],'final_families':settings['final_families'],
        'joint_families':settings['joint_families'],
        'source_hashes':{name:image_sha256(root/name) for name in ['train.jsonl','val.jsonl','test.jsonl','families.json','vocabulary.json']}}
    destination=output/'selection.json'
    if destination.exists():
        previous=json.loads(destination.read_text())
        if previous['identity']!=identity:raise ValueError('Relational reset split identity differs; select a new output')
        return previous
    prior=previously_inspected_families(output.parent,output)
    selected: dict[str,list[dict]]={}
    chosen_families: dict[str,list[str]]={}
    for source_split,name,count in [('train','train',identity['max_training_families']+settings['joint_families']),
                                    ('val','dev',settings['development_families']),('test','final',settings['final_families'])]:
        grouped: dict[str,list[dict]]=defaultdict(list)
        for line in (root/f'{source_split}.jsonl').open():
            row=json.loads(line)
            if row['provenance']['dataset'] not in {'gqa','psg'}:continue
            family=row['source_group']
            canonical=row['provenance']['canonical_image'];registered=registry[canonical]
            if registered['split']!=source_split or registered['source_group']!=family or registered['quarantined']:
                raise ValueError('Existing global family registry differs from external source record')
            if name=='final' and family in prior:continue
            grouped[family].append(row)
        order=_balanced(grouped,count,settings['seed'])
        if name=='train':
            chosen_families['train']=order[:identity['max_training_families']]
            chosen_families['joint']=order[identity['max_training_families']:]
            selected['train']=[row for family in chosen_families['train'] for row in grouped[family]]
            selected['joint']=[row for family in chosen_families['joint'] for row in grouped[family]]
        else:
            chosen_families[name]=order;selected[name]=[row for family in order for row in grouped[family]]
    sets={name:set(values) for name,values in chosen_families.items()}
    if any(sets[a]&sets[b] for a in sets for b in sets if a!=b):raise ValueError('Reset family splits overlap')
    manifest={'identity':identity,'families':chosen_families,'splits':selected,
        'previously_inspected_family_exclusions':len(prior),
        'scope':'Original GQA/PSG records remain separate, partial and complete in storage. No source node/edge truncation, cross-source identity merge or evaluation vocabulary fitting.'}
    atomic_json(destination,manifest)
    return manifest


def restore_registered_pixels(rows: list[dict], output: Path, workers: int = 12) -> dict[str,Path]:
    unique={row['provenance']['image_sha256']:row['image_path'] for row in rows}
    def restore(item: tuple[str,str]) -> tuple[str,Path]:
        digest,path=item
        return digest,registered_coco_pixels(path,digest,output/'pixels')
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return dict(executor.map(restore,unique.items()))


def controlled_reset_suite(settings: dict) -> dict[str,list[dict]]:
    output=Path(settings['output_dir'])/'controlled';output.mkdir(parents=True,exist_ok=True)
    path=output/'manifest.json'
    signature={'seed':settings['seed'],'families':settings['controlled_families'],'version':'relational_controlled_v1'}
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['identity']!=signature:raise ValueError('Controlled family identity differs')
        return saved['splits']
    splits={}
    for split,count in settings['controlled_families'].items():
        rows=[]
        for index in range(count):
            family=f'reset-controlled:{split}:{index}'
            kind=('spatial','attribute_binding','individual_binding')[index%3]
            rng=random.Random(int(_rank(settings['seed'],family)[:16],16))
            background=tuple(rng.randint(215,245) for _ in range(3))
            offset=rng.randint(-15,15)
            for variant in [0,1]:
                image=Image.new('RGB',(384,384),background);draw=ImageDraw.Draw(image)
                if kind=='individual_binding':
                    nodes=[Node(id='a',label='person',attributes=['red']),Node(id='b',label='person',attributes=['blue']),
                           Node(id='h',label='hat',attributes=['yellow']),Node(id='c',label='cup',attributes=['green'])]
                    for x,color in [(100+offset,'red'),(280+offset,'blue')]:
                        draw.ellipse((x-20,100,x+20,140),fill='#bd9b79');draw.rectangle((x-25,145,x+25,265),fill=CONTROLLED_COLORS[color])
                        draw.line((x-18,265,x-24,320),fill='#333333',width=12);draw.line((x+18,265,x+24,320),fill='#333333',width=12)
                    x=100+offset;draw.polygon([(x-30,99),(x,65),(x+30,99)],fill=CONTROLLED_COLORS['yellow'])
                    holder='a' if variant==0 else 'b';cup_x=(100 if holder=='a' else 280)+offset+32
                    draw.line((cup_x-35,170,cup_x,190),fill='#333333',width=9)
                    draw.rectangle((cup_x,175,cup_x+20,200),fill=CONTROLLED_COLORS['green'])
                    edges=[Edge(source='a',target='h',predicate='wearing'),Edge(source=holder,target='c',predicate='holding'),
                           Edge(source='a',target='b',predicate='left of'),Edge(source='b',target='a',predicate='right of')]
                else:
                    positions=[(105+offset,175),(275+offset,175),(190,285)]
                    if variant==1 and kind=='spatial':positions[0],positions[1]=positions[1],positions[0]
                    nodes=[Node(id='a',label='square',attributes=['red']),Node(id='b',label='square',attributes=['blue']),
                           Node(id='c',label='circle',attributes=['green'])]
                    if kind=='attribute_binding' and variant==1:
                        nodes[0].attributes,nodes[1].attributes=nodes[1].attributes,nodes[0].attributes
                    for (x,y),node in zip(positions,nodes):
                        box=(x-29,y-29,x+29,y+29)
                        if node.label=='circle':draw.ellipse(box,fill=CONTROLLED_COLORS[node.attributes[0]])
                        else:draw.rectangle(box,fill=CONTROLLED_COLORS[node.attributes[0]])
                    edges=[]
                    for i,source in enumerate(nodes):
                        for j,target in enumerate(nodes):
                            if i==j:continue
                            x,y=positions[i];u,v=positions[j]
                            if abs(x-u)>45:edges.append(Edge(source=source.id,target=target.id,predicate='left of' if x<u else 'right of'))
                            if abs(y-v)>45:edges.append(Edge(source=source.id,target=target.id,predicate='above' if y<v else 'below'))
                for node in nodes:node.attributes_complete=True
                graph=SceneGraph(nodes=nodes,edges=edges,nodes_complete=True,edges_complete=kind!='individual_binding')
                queries=([{'source':person,'target':item,'predicate':predicate} for person in ['a','b']
                    for item,predicate in [('h','wearing'),('c','holding')]]+
                    [{'source':a,'target':b,'predicate':p} for a,b in [('a','b'),('b','a')]
                    for p in ['left of','right of']]) if kind=='individual_binding' else None
                picture=output/f'{split}_{index}_{variant}.png';image.save(picture)
                rows.append({'id':f'{family}:{variant}','source_group':family,'image_path':str(picture),
                    'split':split,'graph':graph.model_dump(),'variant':variant,'kind':kind,
                    'provenance':{'dataset':'procedural_controlled_only','image_sha256':image_sha256(picture),
                        'complete_relation_scope':list(CONTROLLED_PREDICATES),'complete_edge_queries':queries,
                        'not_a_natural_image_benchmark':True}})
        splits[split]=rows
    atomic_json(path,{'identity':signature,'splits':splits})
    return splits


def reset_vocabulary(settings: dict) -> dict:
    original=json.loads((Path(settings['data_dir'])/'vocabulary.json').read_text())
    additions={'objects':['person','hat','cup','square','circle','unknow'],
        'attributes':list(CONTROLLED_COLORS),'predicates':list(CONTROLLED_PREDICATES)}
    return {name:sorted(set(original[name])|set(values)) for name,values in additions.items()}


def supervised_records(rows: list[dict]) -> tuple[list[dict],list[dict]]:
    admitted=[];unlabeled=[]
    for row in rows:
        if row['graph']['nodes']:
            admitted.append(row)
        else:
            unlabeled.append({'id':row['id'],'family':row['source_group'],
                'reason':'No positively annotated objects; not evidence of an empty scene.',
                'original_record_retained':True,'eligible_for_unlabeled_feature_learning':True})
    return admitted,unlabeled

from pathlib import Path
import hashlib
import json
import random
import numpy as np
from PIL import Image
from .image_data import atomic_json, image_sha256


def difference_hash(path: Path) -> int:
    with Image.open(path) as image:
        values=np.asarray(image.convert('L').resize((9,8),Image.Resampling.BILINEAR))
    return int.from_bytes(np.packbits(values[:,1:]>values[:,:-1]).tobytes(),'big')


def prepare_corpus(settings: dict, root: Path, output: Path) -> list[dict]:
    if settings['sample_size']<1 or not 0<=settings['near_duplicate_hamming']<=7:
        raise ValueError('Require a positive corpus size and dHash distance from zero to seven')
    if not 0<settings['train_fraction']<1 or not 0<settings['val_fraction']<1-settings['train_fraction']:
        raise ValueError('Invalid train/validation/test fractions')
    signature={k:settings[k] for k in ['image_dir','sample_size','seed','exclude_ids','excluded_manifests',
        'family_registry_path','near_duplicate_hamming','train_fraction','val_fraction']}
    path=output/'corpus.json'
    if settings['family_registry_path']:
        signature['family_registry_sha256']=image_sha256(root/settings['family_registry_path'])
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['selection']!=signature:raise ValueError('Corpus selection/split policy changed; choose a new output directory')
        return saved['images']
    excluded=set(settings['exclude_ids'])
    for manifest in settings['excluded_manifests']:
        excluded.update(r['id'] for r in json.loads((root/manifest).read_text())['images'])
    registry=json.loads((root/settings['family_registry_path']).read_text()) if settings['family_registry_path'] else {}
    candidates=sorted(p for p in Path(settings['image_dir']).glob('*.jpg') if p.stem not in excluded)
    random.Random(settings['seed']).shuffle(candidates)
    rows=[];seen=set()
    for candidate in candidates:
        digest=image_sha256(candidate)
        if digest in seen:continue
        seen.add(digest)
        rows.append({'id':candidate.stem,'image_path':str(candidate.resolve()),'image_sha256':digest,
            'difference_hash':f'{difference_hash(candidate):016x}'})
        if len(rows)%1000==0:print(f'Corpus selection: {len(rows)} images',flush=True)
        if len(rows)==settings['sample_size']:break
    if len(rows)!=settings['sample_size']:raise ValueError('Not enough unique source images for requested corpus')
    parents=list(range(len(rows)))
    def find(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    def union(i,j):parents[find(i)]=find(j)
    buckets={};families={}
    for i,row in enumerate(rows):
        value=int(row['difference_hash'],16);near=set()
        for block in range(8):near.update(buckets.get((block,(value>>(block*8))&255),[]))
        for j in near:
            if (value^int(rows[j]['difference_hash'],16)).bit_count()<=settings['near_duplicate_hamming']:union(i,j)
        for block in range(8):buckets.setdefault((block,(value>>(block*8))&255),[]).append(i)
        family=registry.get(row['id'])
        if family is not None:
            if family in families:union(i,families[family])
            families[family]=i
    groups={}
    for i,row in enumerate(rows):groups.setdefault(find(i),[]).append(row)
    for members in groups.values():
        group=hashlib.sha256('|'.join(sorted(r['image_sha256'] for r in members)).encode()).hexdigest()
        point=int(hashlib.sha256(f"{settings['seed']}:{group}".encode()).hexdigest()[:16],16)/2**64
        split='train' if point<settings['train_fraction'] else 'val' if point<settings['train_fraction']+settings['val_fraction'] else 'test'
        for row in members:row.update(source_group='family:'+group,split=split,review_status='unreviewed_by_human')
    report={'selection':signature,'images':rows,'families':len(groups),
        'splits':{s:sum(r['split']==s for r in rows) for s in ['train','val','test']},
        'grouping':'Image-byte identity, provided family registry, and conservative dHash near-duplicate grouping; not exhaustive edit detection.'}
    atomic_json(path,report);print(json.dumps({'selected':len(rows),'families':len(groups),'splits':report['splits']}),flush=True)
    return rows

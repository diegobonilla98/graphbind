from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time
import requests
from graphbind.bulk_corpus import difference_hash
from graphbind.image_data import atomic_json, image_sha256, write_image_rows
from graphbind.pretraining_data import assign_families, convert_record, external_records, fit_training_vocabulary, graph_statistics

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/pretraining_data.json'
SOURCES = {
    'gqa_sceneGraphs.zip': {'url': 'https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip',
        'sha256': '59f6a3f6ac5227bac6cc615508e542dd546e309c7dbbdb666de05e42d7c51989',
        'checksum_origin': 'first downloaded archive; not publisher-supplied'},
    'paco_lvis_v1.zip': {'url': 'https://dl.fbaipublicfiles.com/paco/annotations/paco_lvis_v1.zip',
        'sha256': '02ac4edb22c251e07853e6231d69aec3fad0a180f03de2f8c880650322debc80',
        'checksum_origin': 'publisher README'},
    'vg_image_data.json.zip': {'url': 'https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/image_data.json.zip',
        'sha256': 'b87a94918cb2ff4d952cf1dfeca0b9cf6cd6fd204c2f8704645653be1163681a',
        'checksum_origin': 'published Hugging Face Visual Genome download metadata'},
    'psg.json': {'url': 'https://huggingface.co/datasets/HarborYuan/OpenPSG/resolve/e4ccb5b6a2544329c2e25e1dca1b3679805a68bf/psg.json',
        'sha256': 'd4a8c6df10198fa2a22f56d4c2039aa2b20bdc002db5c0be8ee34a36a06817c1',
        'checksum_origin': 'third-party mirror, pinned commit and first-download hash; not independently matched to publisher archive'}
}


def fetch_annotations(raw: Path, download: bool) -> dict:
    raw.mkdir(parents=True, exist_ok=True)
    def fetch(item):
        name, source = item
        path = raw / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f'Missing {path}; enable download_annotations or supply the archive')
            temporary = path.with_suffix('.part')
            with requests.get(source['url'], stream=True, timeout=60) as response:
                response.raise_for_status()
                with temporary.open('wb') as handle:
                    for block in response.iter_content(1024 * 1024):
                        handle.write(block)
            temporary.replace(path)
        digest = image_sha256(path)
        if source['sha256'] and digest != source['sha256']:
            raise ValueError(f'Annotation checksum mismatch: {path}')
        return name, {**source, 'observed_sha256': digest, 'bytes': path.stat().st_size}
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(fetch, SOURCES.items()))


def prepare(config_path: Path = CONFIG) -> dict:
    settings = json.loads(config_path.read_text())
    for key in ['raw_dir', 'output_dir', 'bulk_corpus']:
        settings[key] = str((ROOT / settings[key]).resolve())
    output = Path(settings['output_dir'])
    if (output / 'report.json').exists():
        raise FileExistsError('Prepared version already exists; preserve it and choose a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    sources = fetch_annotations(Path(settings['raw_dir']), settings['download_annotations'])
    atomic_json(output / 'sources.json', sources)
    atomic_json(output / 'settings.json', settings)
    legacy = {f'coco:{int(p.name)}' for p in Path(settings['legacy_graph_dir']).iterdir() if p.is_dir() and p.name.isdigit()}
    for manifest in settings.get('development_manifests', []):
        legacy.update(f"coco:{int(r['id'])}" for r in json.loads((ROOT / manifest).read_text())['images'])
    bulk = json.loads(Path(settings['bulk_corpus']).read_text())['images']
    locked = {f"coco:{int(r['id'])}": r for r in bulk}
    heldout, index, availability = defaultdict(set), {}, Counter()
    for source in external_records(settings):
        canonical = source['canonical']
        heldout[canonical].add(source['official_split'])
        path = Path(source['image_path'])
        if not path.is_file() and path.name:
            alternative = Path(settings['coco_root']) / 'val2017' / path.name
            if alternative.is_file():
                path = alternative
        if not path.is_file():
            availability[source['dataset'] + ':missing_pixels'] += 1
            continue
        if canonical in legacy:
            availability[source['dataset'] + ':historical_development_excluded'] += 1
            continue
        availability[source['dataset'] + ':available'] += 1
        index.setdefault(canonical, {'canonical': canonical, 'image_path': str(path), 'datasets': set()})['datasets'].add(source['dataset'])
    print(json.dumps({'stage': 'indexed', 'available_unique_images': len(index), 'availability': dict(availability)}), flush=True)
    ranked = sorted(index, key=lambda k: hashlib.sha256(f"{settings['seed']}:{k}".encode()).hexdigest())
    pools = {d: [k for k in ranked if d in index[k]['datasets']] for d in ['gqa', 'paco', 'psg']}
    chosen = set()
    for i in range(max(map(len, pools.values()))):
        for pool in pools.values():
            if i < len(pool):
                chosen.add(pool[i])
            if len(chosen) >= settings['target_unique_images']:
                break
        if len(chosen) >= settings['target_unique_images']:
            break
    def fingerprint(key):
        row = index[key]
        anchor = locked.get(key)
        row = {k: v for k, v in row.items() if k != 'datasets'}
        row.update(image_sha256=image_sha256(row['image_path']), difference_hash=f"{difference_hash(Path(row['image_path'])):016x}")
        if anchor:
            row.update(locked_family=anchor['source_group'], locked_split=anchor['split'])
        official = heldout[key]
        if 'val2017' in Path(row['image_path']).parts:
            official = official | {'test'}
        row['official_split'] = 'test' if 'test' in official else 'val' if 'val' in official else 'train'
        return row
    with ThreadPoolExecutor(max_workers=4) as pool:
        images = list(pool.map(fingerprint, sorted(chosen)))
    print(json.dumps({'stage': 'fingerprinted', 'selected_images': len(images)}), flush=True)
    image_keys = {r['canonical'] for r in images}
    for key, anchor in locked.items():
        if key not in image_keys:
            images.append({'canonical': key, 'image_path': anchor['image_path'], 'image_sha256': anchor['image_sha256'],
                'difference_hash': anchor['difference_hash'], 'locked_family': anchor['source_group'], 'locked_split': anchor['split']})
    families = assign_families(images, settings['seed'], settings['near_duplicate_hamming'])
    atomic_json(output / 'families.json', families)
    image_index = {r['canonical']: r for r in images}
    accepted, quarantined = [], []
    quarantine_path = output / 'quarantine.jsonl'
    with quarantine_path.open('w') as rejected:
        for source in external_records(settings):
            key = source['canonical']
            if key not in chosen:
                continue
            family = families[key]
            source['image_path'] = image_index[key]['image_path']
            try:
                if family['quarantined']:
                    raise ValueError(family['reason'])
                row = convert_record(source, family['split'], family['source_group'])
                row.provenance['image_sha256'] = image_index[key]['image_sha256']
                accepted.append(row)
            except (ValueError, KeyError, TypeError) as error:
                failure = {'dataset': source['dataset'], 'source_id': source['source_id'], 'canonical': key,
                    'error': str(error), 'raw_annotation_retained_in': sources}
                rejected.write(json.dumps(failure) + '\n')
                quarantined.append({k: v for k, v in failure.items() if k != 'raw_annotation_retained_in'})
    for split in ['train', 'val', 'test']:
        write_image_rows(output / f'{split}.jsonl', [r for r in accepted if r.split == split])
    vocabulary = fit_training_vocabulary(accepted)
    vocabulary.save(output / 'vocabulary.json')
    report = {**graph_statistics(accepted), 'target_unique_images': settings['target_unique_images'],
        'availability': dict(availability), 'quarantined_records': len(quarantined),
        'quarantine_reasons': dict(Counter(r['error'] for r in quarantined)),
        'vocabulary_sizes': {k: len(getattr(vocabulary, k)) for k in ['objects', 'attributes', 'predicates']},
        'by_source': {d: graph_statistics([r for r in accepted if r.provenance['dataset'] == d]) for d in pools},
        'review_status': 'unreviewed', 'training_started': False, 'training_gate': 'Show source examples and quality audit before training',
        'created_at': time.time(), 'split_policy': 'Global canonical COCO identity + byte hashes + dHash + immutable bulk families; conflicting official/immutable anchors quarantined',
        'coverage_policy': 'Partial labels only; no absent attributes, relation negatives, or null targets inferred',
        'purpose': 'Parser pretraining, followed by reviewed detailed-data fine-tuning and strict autoencoder reconstruction'}
    atomic_json(output / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    prepare()

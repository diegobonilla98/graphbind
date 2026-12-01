from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
from typing import Iterator
import zipfile
from .image_data import ImageGraphExample
from .schema import Edge, Node, SceneGraph, Vocabulary, normalized_label


def read_archive_json(path: Path, member: str | None = None):
    if path.suffix != '.zip':
        return json.loads(path.read_text())
    with zipfile.ZipFile(path) as archive:
        name = member or next(n for n in archive.namelist() if n.endswith('.json'))
        return json.loads(archive.read(name))


def normalized_box(box: list | tuple, width: int, height: int, xywh: bool = True):
    x, y, a, b = box
    right, bottom = (x + a, y + b) if xywh else (a, b)
    result = (max(0., x / width), max(0., y / height), min(1., right / width), min(1., bottom / height))
    if result[0] >= result[2] or result[1] >= result[3]:
        raise ValueError(f'Degenerate external annotation box: {box}')
    return result


def unique_edges(edges: list[Edge]) -> list[Edge]:
    return list({(e.source, e.target, e.predicate): e for e in edges}.values())


def gqa_graph(record: dict) -> SceneGraph:
    nodes, edges = [], []
    for identity, obj in record['objects'].items():
        nodes.append(Node(id=str(identity), label=normalized_label(obj['name']),
            attributes=sorted({normalized_label(a) for a in obj['attributes']}),
            box=normalized_box([obj['x'], obj['y'], obj['w'], obj['h']], record['width'], record['height'])))
        relations = obj['relations']
        for relation in relations.values() if isinstance(relations, dict) else relations:
            edges.append(Edge(source=str(identity), target=str(relation['object']), predicate=normalized_label(relation['name'])))
    return SceneGraph(nodes=nodes, edges=unique_edges(edges))


def paco_graph(image: dict, annotations: list[dict], categories: dict, attributes: dict, attribute_types: dict) -> SceneGraph:
    nodes, edges = [], []
    for annotation in annotations:
        category = categories[annotation['category_id']]
        label = category['name'].split(':')[-1] if category['supercategory'] == 'PART' else category['name']
        positives = []
        for identity in annotation.get('attribute_ids', []):
            name = attributes[identity]['name']
            group = attribute_types[identity]
            if not annotation.get('unknown_' + group, 0) and not name.startswith('other('):
                positives.append(normalized_label(name))
        nodes.append(Node(id=str(annotation['id']), label=normalized_label(label), attributes=sorted(set(positives)),
            box=normalized_box(annotation['bbox'], image['width'], image['height'])))
        owner = annotation['obj_ann_id']
        if category['supercategory'] == 'PART':
            if owner == annotation['id']:
                raise ValueError('PACO part refers to itself as owner')
            edges.append(Edge(source=str(annotation['id']), target=str(owner), predicate='part of'))
    return SceneGraph(nodes=nodes, edges=unique_edges(edges))


def psg_graph(record: dict, categories: list[str], predicates: list[str]) -> SceneGraph:
    if len(record['annotations']) != len(record['segments_info']):
        raise ValueError('PSG segment/annotation alignment mismatch')
    nodes = []
    for index, annotation in enumerate(record['annotations']):
        if annotation.get('bbox_mode', 0) != 0:
            raise ValueError('Expected PSG absolute xyxy boxes')
        if annotation['category_id'] != record['segments_info'][index]['category_id']:
            raise ValueError('PSG category/segment alignment mismatch')
        nodes.append(Node(id=str(index), label=normalized_label(categories[annotation['category_id']]),
            box=normalized_box(annotation['bbox'], record['width'], record['height'], False)))
    edges = [Edge(source=str(s), target=str(o), predicate=normalized_label(predicates[p])) for s, o, p in record['relations']]
    return SceneGraph(nodes=nodes, edges=unique_edges(edges))


def external_records(settings: dict) -> Iterator[dict]:
    raw = Path(settings['raw_dir'])
    coco_root = Path(settings['coco_root'])
    metadata = read_archive_json(raw / 'vg_image_data.json.zip')
    vg_to_coco = {str(r['image_id']): str(r['coco_id']) for r in metadata if r.get('coco_id') is not None}
    for split, member in [('train', 'train_sceneGraphs.json'), ('val', 'val_sceneGraphs.json')]:
        data = read_archive_json(raw / 'gqa_sceneGraphs.zip', member)
        for identity, record in data.items():
            coco = vg_to_coco.get(str(identity))
            yield {'dataset': 'gqa', 'source_id': str(identity), 'canonical': f'coco:{int(coco)}' if coco else f'vg:{identity}',
                'image_path': str(coco_root / 'train2017' / f'{int(coco):012d}.jpg') if coco else '',
                'official_split': split, 'record': record, 'convert': 'gqa'}
    del data
    for split in ['train', 'val', 'test']:
        data = read_archive_json(raw / 'paco_lvis_v1.zip', f'paco_lvis_v1_{split}.json')
        categories = {c['id']: c for c in data['categories']}
        attributes = {a['id']: a for a in data['attributes']}
        types = {a: name for name, identities in data['attr_type_to_attr_idxs'].items() for a in identities}
        by_image = defaultdict(list)
        for annotation in data['annotations']:
            by_image[annotation['image_id']].append(annotation)
        for image in data['images']:
            yield {'dataset': 'paco', 'source_id': str(image['id']), 'canonical': f"coco:{image['id']}",
                'image_path': str(coco_root / image['file_name']), 'official_split': split,
                'record': (image, by_image[image['id']], categories, attributes, types), 'convert': 'paco'}
        del data, by_image
    data = read_archive_json(raw / 'psg.json')
    test_ids = {str(i) for i in data['test_image_ids']}
    categories = data['thing_classes'] + data['stuff_classes']
    for record in data['data']:
        yield {'dataset': 'psg', 'source_id': str(record['image_id']), 'canonical': f"coco:{int(record['coco_image_id'])}",
            'image_path': str(coco_root / record['file_name']),
            'official_split': 'test' if str(record['image_id']) in test_ids else 'train',
            'record': (record, categories, data['predicate_classes']), 'convert': 'psg'}


def convert_record(source: dict, split: str, family: str) -> ImageGraphExample:
    converter = source['convert']
    graph = gqa_graph(source['record']) if converter == 'gqa' else paco_graph(*source['record']) if converter == 'paco' else psg_graph(*source['record'])
    return ImageGraphExample(id=f"{source['dataset']}:{source['source_id']}", image_path=source['image_path'],
        source_group=family, split=split, graph=graph, provenance={'dataset': source['dataset'],
            'source_id': source['source_id'], 'canonical_image': source['canonical'], 'official_split': source['official_split'],
            'annotation_coverage': 'partial', 'annotation_quality': 'external_unreviewed',
            'use_for': 'partial_parser_supervision', 'decoder_oracle_is_complete': False})


def fit_training_vocabulary(rows: list[ImageGraphExample]) -> Vocabulary:
    objects, attributes, predicates = set(), set(), set()
    for row in rows:
        if row.split != 'train':
            continue
        for node in row.graph.nodes:
            objects.add(normalized_label(node.label))
            attributes.update(normalized_label(a) for a in node.attributes)
        predicates.update(normalized_label(e.predicate) for e in row.graph.edges)
    return Vocabulary(('<null>', '<unknown>', *sorted(objects - {'<null>', '<unknown>'})),
        tuple(sorted(attributes)) or ('unspecified',), tuple(sorted(predicates)) or ('related to',))


def graph_statistics(rows: list[ImageGraphExample]) -> dict:
    counts = sorted(len(r.graph.nodes) for r in rows)
    return {'records': len(rows), 'unique_images': len({r.provenance.get('canonical_image', r.id) for r in rows}),
        'image_families': len({r.source_group for r in rows}),
        'sources': dict(Counter(r.provenance['dataset'] for r in rows)),
        'splits': dict(Counter(r.split for r in rows)), 'nodes': sum(counts),
        'edges': sum(len(r.graph.edges) for r in rows),
        'attributes': sum(len(n.attributes) for r in rows for n in r.graph.nodes),
        'max_nodes': max(counts, default=0), 'p95_nodes': counts[min(len(counts)-1, int(len(counts)*.95))] if counts else 0,
        'all_completeness_flags_false': all(not r.graph.nodes_complete and not r.graph.edges_complete and
            all(not n.attributes_complete for n in r.graph.nodes) for r in rows)}


def assign_families(images: list[dict], seed: int, distance: int = 4) -> dict[str, dict]:
    if not 0 <= distance <= 7:
        raise ValueError('dHash distance must lie between zero and seven')
    parents = list(range(len(images)))
    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    def union(first, second):
        parents[find(first)] = find(second)
    exact, known, buckets = {}, {}, {}
    for i, row in enumerate(images):
        digest = row['image_sha256']
        if digest in exact:
            union(i, exact[digest])
        exact[digest] = i
        if row.get('locked_family'):
            family = row['locked_family']
            if family in known:
                union(i, known[family])
            known[family] = i
        value = int(row['difference_hash'], 16)
        candidates = set()
        for block in range(8):
            candidates.update(buckets.get((block, value >> (8 * block) & 255), []))
        for j in candidates:
            if (value ^ int(images[j]['difference_hash'], 16)).bit_count() <= distance:
                union(i, j)
        for block in range(8):
            buckets.setdefault((block, value >> (8 * block) & 255), []).append(i)
    groups = defaultdict(list)
    for i, row in enumerate(images):
        groups[find(i)].append(row)
    result = {}
    for members in groups.values():
        locked = {r['locked_split'] for r in members if r.get('locked_split')}
        official = {r['official_split'] for r in members if r.get('official_split') in {'val', 'test'}}
        official_split = 'test' if 'test' in official else 'val' if official else None
        conflict = len(locked) > 1 or bool(locked and official_split and locked != {official_split})
        group = 'external-family:' + hashlib.sha256('|'.join(sorted(r['canonical'] for r in members)).encode()).hexdigest()
        point = int(hashlib.sha256(f'{seed}:{group}'.encode()).hexdigest()[:16], 16) / 2**64
        split = next(iter(locked)) if len(locked) == 1 else official_split or ('train' if point < .9 else 'val' if point < .95 else 'test')
        for row in members:
            result[row['canonical']] = {'split': split, 'source_group': group, 'quarantined': conflict,
                'reason': 'Conflicting immutable/official split anchors' if conflict else None}
    return result

"""Prepare exact horizontal interventions on cached natural GQA image families."""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.latent_graph_reporting import render_semantic_graphs
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'natural_direction_pairs'
LIMITS = {'train': 96, 'development': 32}
INVERSE = {'to the left of': 'to the right of', 'to the right of': 'to the left of'}
MINIMUM_HORIZONTAL_CENTER_GAP = .12


def horizontal_order_graph(graph: SceneGraph) -> SceneGraph:
    """Keep the inventory and the source-asserted lateral relations with clear box separation."""
    centers = {node.id: (node.box[0]+node.box[2])/2 for node in graph.nodes if node.box is not None}
    edges = []
    for edge in graph.edges:
        if (edge.status != 'present' or edge.predicate not in INVERSE
                or edge.source not in centers or edge.target not in centers):
            continue
        left, right = (edge.source, edge.target) if edge.predicate == 'to the left of' else (edge.target, edge.source)
        if centers[right] - centers[left] >= MINIMUM_HORIZONTAL_CENTER_GAP:
            edges.append(edge)
    return SceneGraph(nodes=graph.symbols_only().nodes, edges=edges)


def reflect_graph(graph: SceneGraph) -> SceneGraph:
    return SceneGraph(nodes=graph.nodes, edges=[
        edge.model_copy(update={'predicate': INVERSE[edge.predicate]}) for edge in graph.edges
    ])


def make_manifest() -> dict:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    path = DESTINATION/'manifest.json'
    if path.exists():
        return json.loads(path.read_text())
    cohort = json.loads((OUTPUT/'gqa_readiness_cohort'/'manifest.json').read_text())
    images = DESTINATION/'images'
    images.mkdir(exist_ok=True)
    splits, counts = {}, {}
    for split, limit in LIMITS.items():
        candidates = sorted(cohort[split], key=lambda row: hashlib.sha256(
            f'{SEED}:natural-horizontal:{row["id"]}'.encode()).digest())
        pairs, rejected = [], 0
        for row in candidates:
            original = horizontal_order_graph(SceneGraph.model_validate(row['graph']))
            reflected = reflect_graph(original)
            if not original.edges or canonical_graph_json(original) == canonical_graph_json(reflected):
                rejected += 1
                continue
            if canonical_graph_json(original, False) != canonical_graph_json(reflected, False):
                raise ValueError('Horizontal graph intervention changed the inventory')
            source_path = SOURCE/'pixels'/Path(row['image_path']).name
            source_sha = image_sha256(source_path)
            if source_sha != row['provenance']['image_sha256']:
                raise ValueError(f"Pixels changed for {row['id']}")
            mirrored_path = images/f'{row["id"].replace(":", "_")}_reflection.png'
            with Image.open(source_path) as image:
                mirror = ImageOps.mirror(image.convert('RGB'))
                if mirror.tobytes() == image.convert('RGB').tobytes():
                    rejected += 1
                    continue
                mirror.save(mirrored_path)
            group = row['source_group']
            pair = {'source_record': row['id'], 'family': group, 'original': {
                'id': row['id']+':original', 'image_path': str(source_path), 'source_group': group,
                'graph': original.model_dump(), 'provenance': row['provenance'],
            }, 'mirrored': {
                'id': row['id']+':mirrored', 'image_path': str(mirrored_path), 'source_group': group,
                'graph': reflected.model_dump(),
                'provenance': row['provenance'] | {
                    'image_sha256': image_sha256(mirrored_path), 'original_image_sha256': source_sha,
                    'transform': 'horizontal_pixel_reflection',
                },
            }}
            pairs.append(pair)
            if len(pairs) == limit:
                break
        if len(pairs) != limit:
            raise ValueError(f'Only {len(pairs)} admissible {split} direction families')
        splits[split] = pairs
        counts[split] = dict(admitted=len(pairs), rejected_before_limit=rejected,
                             retained_original_direction_edges=sum(len(p['original']['graph']['edges']) for p in pairs))
    ids = {s:{p['family'] for p in pairs} for s,pairs in splits.items()}
    hashes = {s:{p[v]['provenance']['image_sha256'] for p in pairs for v in ('original','mirrored')}
              for s,pairs in splits.items()}
    if ids['train'] & ids['development'] or hashes['train'] & hashes['development']:
        raise ValueError('Natural pair split overlaps in image family or bytes')
    for split in splits:
        if len(hashes[split]) != 2*len(splits[split]):
            raise ValueError(f'Duplicate image bytes in the {split} direction pairs')
    manifest = dict(splits=splits, counts=counts, minimum_horizontal_center_gap=MINIMUM_HORIZONTAL_CENTER_GAP,
                    scope='Partial GQA inventories plus source-positive, box-supported horizontal ordering. '
                          'No other relations enter this controlled view. Exact native features of both real photo views. '
                          'The direction intervention preserves node symbols and reverses lateral predicates.')
    atomic_json(path,manifest)
    examples = [splits['development'][0][key] for key in ('original','mirrored')]
    render_semantic_graphs([row | {'prediction': row['graph']} for row in examples], DESTINATION/'review.png',
                           'Natural horizontal intervention',
                           'Source-supported lateral view. The mirrored pixels and relative directions both change.')
    return manifest


def cache_features(manifest: dict) -> None:
    settings = json.loads(SETTINGS.read_text())
    contract = NativeFeatureContract()
    controller = LatentGraphLM(settings['model_id'], settings['revision'],
                              local_model_path=settings['local_model_path'], max_pixels=384**2)
    cache = DESTINATION/'native_features'
    cache.mkdir(exist_ok=True)
    complete = 0
    for pairs in manifest['splits'].values():
        for pair in pairs:
            row = pair['mirrored']
            sha = row['provenance']['image_sha256']
            stored = cache/f'{sha}.pt'
            if not stored.exists():
                native = extract_native_features(controller,Path(row['image_path']),contract)
                if native.image_sha256 != sha:
                    raise ValueError(f"Mirrored pixels changed for {row['id']}")
                native.save(stored)
            complete += 1
            if complete % 16 == 0:
                atomic_json(DESTINATION/'feature_cache_state.json', {'mirrored': complete})
    atomic_json(DESTINATION/'feature_cache_state.json', {'mirrored': complete, 'complete': True})


if __name__ == '__main__':
    print(json.dumps(make_manifest()['counts'],indent=2))

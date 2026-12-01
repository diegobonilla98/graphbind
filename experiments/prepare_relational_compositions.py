"""Render role swaps with disjoint compositions, then cache the frozen Qwen spatial target."""
from itertools import combinations
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw

from experiments.calibrate_relational_target import OUTPUT, SEED
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_features import NativeFeatureContract, NativeFeatureRecord, extract_native_features
from graphbind.schema import Edge, Node, SceneGraph

DESTINATION = OUTPUT / 'compositions'
COLORS = {'red': '#d13e46', 'blue': '#3593d0', 'orange': '#e78236', 'purple': '#8d4fbd'}
FAMILIES_PER_COMPOSITION = {'train': 10, 'seen_codes': 3, 'unseen_codes': 4}


def render(shirts: tuple[str, str], hat_side: int, cup_side: int, seed: int, path: Path) -> None:
    rng = random.Random(seed)
    background = tuple(rng.randint(215, 245) for _ in range(3))
    color_skin = ['#bd9b79', '#cba382']
    image = Image.new('RGB', (384, 384), background)
    draw = ImageDraw.Draw(image)
    center = [rng.randint(84, 111), rng.randint(273, 300)]
    ground = rng.randint(310, 329)
    for side, (x, shirt) in enumerate(zip(center, shirts)):
        color = COLORS[shirt]
        draw.line(((x-18, ground-60), (x-25, ground)), fill='#313849', width=13)
        draw.line(((x+18, ground-60), (x+24, ground)), fill='#313849', width=13)
        draw.ellipse((x-19, ground-214, x+19, ground-174), fill=color_skin[side])
        draw.rounded_rectangle((x-24, ground-173, x+24, ground-61), radius=7, fill=color)
        draw.line(((x-21, ground-159), (x-31, ground-108)), fill=color, width=10)
        turn = 1 if side == 0 else -1
        hand = (x+turn*(45 if cup_side == side else 32), ground-(120 if cup_side == side else 99))
        draw.line(((x+turn*19, ground-154), hand), fill=color, width=10)
        if cup_side == side:
            draw.rounded_rectangle((hand[0]-11, hand[1]-24, hand[0]+11, hand[1]+3), radius=4, fill='#118b54')
            draw.arc((hand[0]+5, hand[1]-20, hand[0]+19, hand[1]-4), 250, 110, fill='#118b54', width=4)
        if hat_side == side:
            draw.polygon([(x-28, ground-205), (x, ground-237), (x+28, ground-205)], fill='#f6bc29')
    image.save(path)


def scene(shirts: tuple[str, str], hat_side: int, cup_side: int) -> SceneGraph:
    persons = ('left_person', 'right_person')
    return SceneGraph(
        nodes=[Node(id=key, label='person', attributes=[shirt], attributes_complete=True)
               for key, shirt in zip(persons, shirts)] + [
            Node(id='hat', label='hat', attributes=['yellow'], attributes_complete=True),
            Node(id='cup', label='cup', attributes=['green'], attributes_complete=True),
        ],
        edges=[
            Edge(source=persons[0], target=persons[1], predicate='left of'),
            Edge(source=persons[1], target=persons[0], predicate='right of'),
            Edge(source=persons[hat_side], target='hat', predicate='wearing'),
            Edge(source=persons[cup_side], target='cup', predicate='holding'),
        ],
        nodes_complete=True, edges_complete=False,
    )


def check_splits(splits: dict) -> tuple[int, int, int]:
    code_sets, fact_sets, hashes, families = {}, {}, {}, {}
    for split, rows in splits.items():
        code_sets[split], fact_sets[split] = set(), set()
        hashes[split] = {row['provenance']['image_sha256'] for row in rows}
        families[split] = {row['source_group'] for row in rows}
        for row in rows:
            graph = SceneGraph.model_validate(row['graph'])
            code_sets[split].add(canonical_graph_json(graph))
            nodes = {node.id: (node.label, tuple(sorted(node.attributes))) for node in graph.nodes}
            fact_sets[split].update((nodes[e.source], e.predicate, nodes[e.target]) for e in graph.edges)
    train, seen, unseen = (code_sets[s] for s in ('train', 'seen_codes', 'unseen_codes'))
    if seen != train or unseen & train or fact_sets['unseen_codes'] - fact_sets['train']:
        raise ValueError('Whole-graph holdout must preserve the training support of the component facts')
    for left, right in combinations(splits, 2):
        if hashes[left] & hashes[right] or families[left] & families[right]:
            raise ValueError('Overlapping image bytes or render families across composition splits')
    return len(train), len(seen), len(unseen)


def make_manifest() -> dict:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest_path = DESTINATION / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        check_splits(manifest['splits'])
        return manifest
    images = DESTINATION / 'images'
    images.mkdir(exist_ok=True)
    splits = {name: [] for name in FAMILIES_PER_COMPOSITION}
    for pair_index, pair in enumerate(combinations(COLORS, 2)):
        for orientation, shirts in enumerate((pair, pair[::-1])):
            for split, count in FAMILIES_PER_COMPOSITION.items():
                # For each bag, hold out one shirt ordering × hat wearer combination.
                # All local relation facts remain represented somewhere in TRAIN.
                unseen_hat_side = (pair_index + orientation) % 2
                hat_side = unseen_hat_side if split == 'unseen_codes' else 1 - unseen_hat_side
                for repeat in range(count):
                    family = f'relational-composition:{split}:{pair_index}:{orientation}:{repeat}'
                    seed = random.Random(f'{SEED}:{family}').randrange(2**63)
                    for cup_side in (0, 1):
                        row_id = f'{family}:{cup_side}'
                        path = images / f'{row_id.replace(":", "_")}.png'
                        render(shirts, hat_side, cup_side, seed, path)
                        graph = scene(shirts, hat_side, cup_side)
                        splits[split].append(dict(
                            id=row_id, image_path=str(path), source_group=family, variant=cup_side, kind='holding',
                            graph=graph.model_dump(),
                            provenance=dict(dataset='procedural_controlled_only', image_sha256=image_sha256(path),
                                            complete_relation_scope=['left of', 'right of', 'wearing', 'holding']),
                        ))
    train, seen, unseen = check_splits(splits)
    manifest = dict(splits=splits, train_graph_codes=train, seen_graph_codes=seen, unseen_graph_codes=unseen,
                    scope='Exact controlled person/hat/cup graphs. Only who holds the cup changes within a family. '
                          'New-code evaluation withholds color pair × layout × hat wearer combinations.')
    atomic_json(manifest_path, manifest)
    return manifest


def cache_features(manifest: dict) -> None:
    settings = json.loads(SETTINGS.read_text())
    contract = NativeFeatureContract()
    cache = DESTINATION / 'native_features'
    rows = [row for split in manifest['splits'].values() for row in split]
    unique = {row['provenance']['image_sha256']: row for row in rows}
    missing = [(sha, row) for sha, row in unique.items() if not (cache/f'{sha}.pt').exists()]
    if missing:
        controller = LatentGraphLM(settings['model_id'], settings['revision'],
                                  local_model_path=settings['local_model_path'], max_pixels=384**2)
        for i, (sha, row) in enumerate(missing, start=1):
            record = extract_native_features(controller, Path(row['image_path']), contract)
            if record.image_sha256 != sha:
                raise ValueError('Rendered pixel bytes differ from the saved composition manifest')
            record.save(cache/f'{sha}.pt')
            if i % 32 == 0:
                print(f'Cached {i}/{len(missing)} new feature tensors', flush=True)
    for sha in unique:
        record = NativeFeatureRecord.load(cache/f'{sha}.pt', contract)
        if record.image_sha256 != sha:
            raise ValueError('Cached features differ from the composition image')
    atomic_json(DESTINATION/'cache.json', dict(rows=len(rows), unique_pixels=len(unique), contract=contract.fingerprint()))


if __name__ == '__main__':
    cache_features(make_manifest())

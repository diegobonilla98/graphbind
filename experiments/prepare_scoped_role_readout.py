"""Lock a natural interaction cohort and produce a contact sheet for foil review."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.train_relational_residual import reviewed_reassignment
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import Edge, Node, SceneGraph

DESTINATION = OUTPUT / 'scoped_natural_role_readout'
SITE = (5, 5)
GRID = 12
TRAIN_COUNT = 224
TRANSFER_COUNT = 64
REVIEW_COUNT = 32
ROLES = frozenset({'holding', 'wearing'})
PEOPLE = frozenset({'person', 'man', 'woman', 'boy', 'girl', 'child', 'people', 'player',
                    'skier', 'skateboarder', 'guy', 'kid'})
LOCATION = 'located in fixed image region'
REGIONS = tuple(f'{y} {x} third of image'
                for y in ('upper', 'middle', 'lower') for x in ('left', 'center', 'right'))


def priority(namespace: str, key: str) -> bytes:
    return sha256(f'{SEED}:scoped-role:{namespace}:{key}'.encode()).digest()


def padded_box(box, size):
    width, height = size
    side = NativeFeatureContract().image_side
    if width >= height:
        resized = side, round(height * side / width)
    else:
        resized = round(width * side / height), side
    offset = tuple(round((side - length) / 2) for length in resized)
    return tuple((value * resized[i % 2] + offset[i % 2]) / side for i, value in enumerate(box))


def at_fixed_site(box) -> bool:
    x, y = ((p + .5) / GRID for p in (SITE[1], SITE[0]))
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def interaction_edges(graph: SceneGraph) -> list[Edge]:
    people = {n.id for n in graph.nodes if n.label in PEOPLE}
    return [e for e in graph.edges if e.status == 'present' and e.predicate in ROLES and e.source in people]


def scoped_graph(graph: SceneGraph, size: tuple[int, int]) -> SceneGraph:
    physical = graph.symbols_only().nodes
    if set(REGIONS) & {n.label for n in physical}:
        raise ValueError('The source ontology collides with an explicit location anchor')
    anchors = [Node(id=f'fixed_region_{i}', label=label) for i, label in enumerate(REGIONS)]
    location_edges = []
    for node in graph.nodes:
        if node.box is not None:
            x1, y1, x2, y2 = padded_box(node.box, size)
            x = min(2, int(3 * (x1 + x2) / 2))
            y = min(2, int(3 * (y1 + y2) / 2))
            location_edges.append(Edge(source=node.id, target=anchors[3*y + x].id, predicate=LOCATION))
    return SceneGraph(nodes=physical + anchors, edges=interaction_edges(graph) + location_edges)


def candidates(rows: list[dict], excluded: set[str], scope: str) -> list[dict]:
    result = []
    families, pixels = set(excluded), set()
    ordered = sorted(rows, key=lambda r: priority('source', r['id']))
    for row in ordered:
        family, provenance = row['source_group'], row['provenance']
        digest = provenance['image_sha256']
        if provenance['dataset'] != scope or family in families or digest in pixels:
            continue
        graph = SceneGraph.model_validate(row['graph'])
        edges = interaction_edges(graph)
        if not edges:
            continue
        nodes = {n.id: n for n in graph.nodes}
        path = SOURCE / 'pixels' / Path(row['image_path']).name
        with Image.open(path) as photo:
            size = photo.size
        eligible = [e for e in edges if nodes[e.source].box and nodes[e.target].box
                    and at_fixed_site(padded_box(nodes[e.target].box, size))]
        if not eligible:
            continue
        result.append({'row': row, 'size': size, 'source_graph': graph, 'eligible': eligible})
        families.add(family)
        pixels.add(digest)
    return result


def candidate_foil(example: dict, graph: SceneGraph) -> dict | None:
    row, annotated = example['row'], example['source_graph']
    nodes = {n.id: n for n in annotated.nodes}
    recorded = {(e.source, e.target, e.predicate) for e in annotated.edges
                if e.status != 'absent'}
    for edge in sorted(example['eligible'], key=lambda e: (e.predicate, e.source, e.target)):
        subject = nodes[edge.source]
        for foil in sorted(annotated.nodes, key=lambda n: n.id):
            if (foil.id in {edge.source, edge.target} or foil.label != subject.label or not foil.box
                    or (foil.id, edge.target, edge.predicate) in recorded):
                continue
            review = {'source': edge.source, 'target': edge.target, 'predicate': edge.predicate,
                      'wrong_source': foil.id}
            try:
                wrong = reviewed_reassignment(graph, review)
            except ValueError as error:
                if 'isomorphic' not in str(error):
                    raise
                continue
            return review | {'id': row['id'], 'wrong_graph': wrong.model_dump(),
                             'labels': [subject.label, nodes[edge.target].label, foil.label],
                             'boxes': [subject.box, nodes[edge.target].box, foil.box]}
    return None


def contact_sheets(review: list[dict], rows: dict[str, dict], destination: Path, pixel_directory=SOURCE/'pixels') -> None:
    colors = ('#31e781', '#ffba4e', '#ff5e85')
    font = ImageFont.truetype('DejaVuSans.ttf', 15)
    for start in range(0, len(review), 6):
        sheet = Image.new('RGB', (1040, 930), '#212126')
        caption = ImageDraw.Draw(sheet)
        for i, item in enumerate(review[start:start + 6]):
            x, y = (i % 2)*520, (i // 2)*310
            record = rows[item['id']]
            path = pixel_directory / Path(record['image_path']).name
            with Image.open(path) as source:
                original = ImageOps.contain(source.convert('RGB'), (506, 268))
            draw = ImageDraw.Draw(original)
            for color, box in zip(colors, item['boxes']):
                draw.rectangle(tuple(v * original.size[j % 2] for j, v in enumerate(box)), outline=color, width=3)
            sheet.paste(original, (x + 7, y + 32))
            caption.text((x+7, y+5), f'{start+i+1:02}  {item["id"]}   {item["predicate"]}   '
                         f'{item["labels"][0]} → {item["labels"][1]}', font=font, fill='white')
        sheet.save(destination / f'review_{start//6+1}.jpg', quality=93)


def prepare(scope='gqa', destination=DESTINATION, train_count=TRAIN_COUNT,
            transfer_count=TRANSFER_COUNT, review_count=REVIEW_COUNT, reserve_review_first=False) -> dict:
    destination.mkdir(parents=True, exist_ok=False)
    prior = set()
    for previous_scope in ('gqa', 'psg'):
        cohort = json.loads((OUTPUT/f'{previous_scope}_readiness_cohort'/'manifest.json').read_text())
        prior.update(row['source_group'] for split in ('train', 'development') for row in cohort[split])
    if destination != DESTINATION:
        earlier = json.loads((DESTINATION/'protocol.json').read_text())['splits']
        prior.update(row['source_group'] for group in earlier.values() for row in group)
    rows = json.loads((SOURCE/'selection.json').read_text())['splits']['train']
    eligible = candidates(rows, prior, scope)
    eligible.sort(key=lambda e: priority('held-out-family', e['row']['source_group']))
    groups = {'transfer':eligible[:transfer_count], 'review':[]}
    foils = []
    first_review = transfer_count if reserve_review_first else transfer_count+train_count
    for example in eligible[first_review:]:
        if len(foils) == review_count:
            break
        graph = scoped_graph(example['source_graph'], example['size'])
        foil = candidate_foil(example, graph)
        if foil is not None:
            groups['review'].append(example)
            foils.append(foil)
    reviewed_ids = {f['id'] for f in foils}
    groups['train'] = [e for e in eligible[transfer_count:] if e['row']['id'] not in reviewed_ids][:train_count]
    if len(groups['train']) != train_count or len(groups['transfer']) != transfer_count or len(foils) < 12:
        raise ValueError(f'Insufficient scoped cases: {len(eligible)} eligible and {len(foils)} review candidates')
    manifest = {}
    selected = {}
    for split, group in groups.items():
        manifest[split] = []
        for item in group:
            row = item['row']
            path = SOURCE / 'pixels' / Path(row['image_path']).name
            digest = row['provenance']['image_sha256']
            if image_sha256(path) != digest or not (SOURCE/'native_features'/f'{digest}.pt').is_file():
                raise ValueError(f'Unregistered pixels or missing features for {row["id"]}')
            selected[row['id']] = row
            manifest[split].append(row | {'graph': scoped_graph(item['source_graph'], item['size']).model_dump()})
    protocol = {'site_0based_row_column': SITE, 'layer': 'final', 'roles': sorted(ROLES),
                'source': f'{scope.upper()}, v26 global TRAIN, split afresh by family before fitting any readout',
                'scope': 'At least one supplied holding/wearing target box encloses the fixed cell centre. '
                         'The cell location is chosen in advance. Boxes select cases and compile location facts. '
                         'All supplied positive object labels and attached attributes remain in the inventory. '
                         'Only holding/wearing positives from declared person categories enter the interaction view. '
                         'The preexisting GQA/PSG readiness families are excluded. No reserved FINAL targets are read.',
                'minimum_useful_fve_gain': .01, 'seed': SEED,
                'review_reserved_before_fit_selection':reserve_review_first,
                'eligible_families': len(eligible), 'excluded_prior_readiness_families': len(prior),
                'counts': {split:len(values) for split, values in manifest.items()},
                'transfer_role_counts': dict(Counter(e.predicate for item in groups['transfer'] for e in item['eligible'])),
                'splits': manifest}
    atomic_json(destination/'protocol.json', protocol)
    atomic_json(destination/'review_candidates.json', foils)
    contact_sheets(foils, selected, destination)
    return {key:value for key, value in protocol.items() if key != 'splits'}


if __name__ == '__main__':
    print(json.dumps(prepare(), indent=2))

"""Select a fixed PSG-only natural pilot from the existing frozen feature registry."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_reporting import render_semantic_graphs

DESTINATION = OUTPUT / 'psg_readiness_cohort'
TRAIN_FAMILIES = 384
DEV_FAMILIES = 64


def unique_scoped_rows(records, scope, exclude_families=frozenset()):
    chosen = []
    used_families = set(exclude_families)
    used_pixels = set()
    scored = sorted(records, key=lambda r: hashlib.sha256(f'{SEED}:{r["id"]}'.encode()).digest())
    for row in scored:
        family = row['source_group']
        sha = row['provenance']['image_sha256']
        if (row['provenance']['dataset'] == scope and row['graph']['nodes']
                and family not in used_families and sha not in used_pixels):
            chosen.append(row)
            used_families.add(family)
            used_pixels.add(sha)
    return chosen


def prepare(scope='psg'):
    if scope not in {'psg','gqa'}:
        raise ValueError('Expected one existing natural annotation scope')
    destination = OUTPUT / f'{scope}_readiness_cohort'
    destination.mkdir(parents=True, exist_ok=False)
    all_scopes = json.loads((SOURCE/'selection.json').read_text())['splits']
    inspected = set()
    for path in (SOURCE/'warmstarts').glob('*_graph_completed.json'):
        inspected.update(r['family'] for r in json.loads(path.read_text())['last']['records'])
    train = unique_scoped_rows(all_scopes['train'], scope)[:TRAIN_FAMILIES]
    dev = unique_scoped_rows(all_scopes['dev'], scope, inspected)[:DEV_FAMILIES]
    if len(train) != TRAIN_FAMILIES or len(dev) != DEV_FAMILIES:
        raise ValueError('The cached natural selection is smaller than the prespecified pilot')
    for key in (lambda r: r['source_group'], lambda r: r['provenance']['image_sha256']):
        if {key(r) for r in train} & {key(r) for r in dev}:
            raise ValueError(f'{scope} readiness split overlap')
    counts = {}
    for name, rows in [('train',train), ('development',dev)]:
        graph_nodes = sum(len(r['graph']['nodes']) for r in rows)
        predicates = Counter(e['predicate'] for r in rows for e in r['graph']['edges'] if e['status'] == 'present')
        missing = [r['id'] for r in rows if not (SOURCE/'native_features'/f'{r["provenance"]["image_sha256"]}.pt').exists()]
        if missing:
            raise ValueError(f'Native cached targets missing for {missing}')
        counts[name] = dict(rows=len(rows), images=len(rows), nodes=graph_nodes,
                            edges=sum(predicates.values()), predicates=len(predicates),
                            no_edges=sum(not r['graph']['edges'] for r in rows))
    examples = []
    for row in train[:3]:
        pixels = SOURCE/'pixels'/Path(row['image_path']).name
        if image_sha256(pixels) != row['provenance']['image_sha256']:
            raise ValueError(f'Example pixels differ from the registered target: {row["id"]}')
        examples.append(dict(id=row['id'], image_path=str(pixels), prediction=row['graph']))
    render_semantic_graphs(examples, destination/'training_examples.png',
                           f'{scope.upper()} training examples with supplied partial graphs',
                           'Source positives only. Boxes remain external to the decoder. Full annotations are in the HTML.')
    summary = dict(counts=counts, excluded_prior_warmstart_development_families=len(inspected),
                   examples=[r['id'] for r in examples],
                   scope=f'Existing partial {scope.upper()} records, one record per family. Missing facts remain unobserved.',
                   train=train, development=dev)
    atomic_json(destination/'manifest.json', summary)
    return counts


if __name__ == '__main__':
    print(json.dumps(prepare(), indent=2))

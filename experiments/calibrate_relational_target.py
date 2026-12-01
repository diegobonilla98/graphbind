"""Estimate spatial reconstruction gains from training-only graph conditional means."""
from collections import defaultdict
import json
from pathlib import Path

import torch

from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/relational_reset_20261105_v26'
OUTPUT = ROOT / 'runs/relational_readiness_20261129'
SEED = 20261129


def codes(row: dict) -> tuple[str, str]:
    graph = SceneGraph.model_validate(row['graph'])
    return canonical_graph_json(graph), canonical_graph_json(graph, include_edges=False)


def calibrate() -> dict:
    manifest = json.loads((SOURCE / 'controlled/manifest.json').read_text())['splits']
    train, dev = (manifest[split] for split in ('train', 'dev'))
    for key in (
        lambda row: row['source_group'],
        lambda row: row['provenance']['image_sha256'],
    ):
        if {key(r) for r in train} & {key(r) for r in dev}:
            raise ValueError('Controlled TRAIN and DEV must have disjoint families and pixels')
    contract = NativeFeatureContract()
    sums = defaultdict(lambda: torch.zeros(4, contract.tokens, contract.channels, dtype=torch.float64))
    counts = defaultdict(int)
    level_square_sum = torch.zeros(4, 1, 1, dtype=torch.float64)
    for row in train:
        levels = feature_for(row, SOURCE, contract).levels.double()
        for code in (*codes(row), 'mean'):
            sums[code] += levels
            counts[code] += 1
        level_square_sum += levels.square().mean((1, 2), keepdim=True)
    means = {code: value / counts[code] for code, value in sums.items()}
    mean = means['mean']
    variance = (level_square_sum / len(train) - mean.square().mean((1, 2), keepdim=True)).clamp_min(1e-6)
    pairs = defaultdict(list)
    for row in dev:
        pairs[row['source_group']].append(row)
    results = []
    for family, (first, second) in pairs.items():
        first_full, first_bag = codes(first)
        second_full, second_bag = codes(second)
        if first_full == second_full or first_bag != second_bag:
            raise ValueError(f'Pair {family} does not isolate a graph change')
        for row, full, swapped in ((first, first_full, second_full), (second, second_full, first_full)):
            levels = feature_for(row, SOURCE, contract).levels.float()
            full_error, bag_error, baseline, wrong = (
                ((levels - means[key]).square() / variance).mean().item()
                for key in (full, first_bag, 'mean', swapped)
            )
            results.append(dict(id=row['id'], family=family, kind=row['kind'], error=full_error,
                                bag_error=bag_error, baseline=baseline, swapped_error=wrong,
                                gain=bag_error-full_error, swap_gain=wrong-full_error,
                                correct=float(full_error < wrong) + .5*float(full_error == wrong), total=1))
    return {
        'train_rows': len(train), 'dev_rows': len(dev), 'full_codes_train': len({codes(r)[0] for r in train}),
        'bag_codes_train': len({codes(r)[1] for r in train}),
        'full_fve': 1-sum(r['error'] for r in results)/sum(r['baseline'] for r in results),
        'bag_fve': 1-sum(r['bag_error'] for r in results)/sum(r['baseline'] for r in results),
        'full_minus_bag': family_interval(results, 'gain', 'baseline', SEED, 10000),
        'role_discrimination': family_interval(results, 'correct', 'total', SEED, 10000),
        'by_template': {
            kind: family_interval([r for r in results if r['kind'] == kind], 'gain', 'baseline', SEED, 10000)
            for kind in sorted({r['kind'] for r in results})
        },
        'records': results,
        'scope': 'TRAIN conditional means. Existing controlled DEV renders with graph codes shared across splits.',
    }


if __name__ == '__main__':
    torch.set_num_threads(4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = calibrate()
    atomic_json(OUTPUT / 'spatial_lookup.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))

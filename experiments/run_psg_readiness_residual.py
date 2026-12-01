"""Use the prepared PSG-only cohort for a bounded natural spatial decoder comparison."""
import json

from experiments.audit_psg_role_annotations import OUTPUT as EVIDENCE
from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.prepare_natural_relational_readiness import DESTINATION
from experiments.train_relational_residual import run


def prepare_training_view(train: list[dict], flagged: dict) -> list[dict]:
    # The visually inspected truck assertion is omitted from supervision only.
    known = ('psg:2380467', '5', 'eating', '21')
    if not any((known[0], e['source'], e['predicate'], e['target']) == known
               for e in flagged.get(known[0], [])):
        raise ValueError('Raw-source evidence for the reviewed training omission is unavailable')
    view = []
    removed = 0
    for row in train:
        kept = []
        for edge in row['graph']['edges']:
            if (row['id'], edge['source'], edge['predicate'], edge['target']) == known:
                removed += 1
            else:
                kept.append(edge)
        view.append(row | {'graph': row['graph'] | {'edges': kept}})
    if removed != 1:
        raise ValueError('Expected exactly one reviewed edge omission in the prepared PSG study')
    return view


if __name__ == '__main__':
    data = json.loads((DESTINATION/'manifest.json').read_text())
    review = json.loads((DESTINATION/'role_review.json').read_text())
    quality = json.loads((EVIDENCE/'psg_role_quality.json').read_text())
    train = prepare_training_view(data['train'], quality['cohorts']['pilot_training']['flagged_edges'])
    run(train, {'psg_partial_dev': data['development']}, SOURCE, OUTPUT/'psg_spatial_residual',
        checkpoint=SOURCE/'supervised_initialization.pt', epochs=2, reviewed_swaps=review['accepted'])

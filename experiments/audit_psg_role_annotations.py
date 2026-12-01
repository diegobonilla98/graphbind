"""Trace unmistakably suspect animate-subject relations to raw PSG records."""
import json

from experiments.calibrate_relational_target import OUTPUT, ROOT
from experiments.prepare_natural_relational_readiness import DESTINATION as PILOT
from graphbind.image_data import atomic_json
from graphbind.pretraining_data import psg_graph

VEHICLES = frozenset(('car', 'truck', 'bus', 'train', 'boat', 'airplane', 'motorcycle', 'bicycle'))
ANIMATE_ACTIONS = frozenset(('eating', 'drinking', 'biting', 'kissing', 'talking to'))


def profile(rows):
    suspicious = {}
    total = 0
    for row in rows:
        graph = row['graph']
        labels = {n['id']: n['label'] for n in graph['nodes']}
        edges = [e for e in graph['edges'] if e['status'] == 'present']
        total += len(edges)
        selected = [e | {'subject_label': labels[e['source']], 'object_label': labels[e['target']]}
                    for e in edges if e['predicate'] in ANIMATE_ACTIONS and labels[e['source']] in VEHICLES]
        if selected:
            suspicious[row['id']] = selected
    count = sum(map(len, suspicious.values()))
    return dict(records=len(rows), positives=total, flagged_records=len(suspicious), flagged_positive_edges=count,
                flagged_edges=suspicious)


def audit():
    reports = {}
    for split in ('train', 'val'):
        path = ROOT / f'data/pretraining/external_v1/{split}.jsonl'
        with path.open() as lines:
            rows = [row for line in lines if (row := json.loads(line))['provenance']['dataset'] == 'psg']
        reports[split] = profile(rows)
    pilot = json.loads((PILOT/'manifest.json').read_text())
    reports['pilot_training'] = profile(pilot['train'])
    reports['pilot_development'] = profile(pilot['development'])
    raw = json.loads((ROOT/'data/pretraining/raw/psg.json').read_text())
    flagged = {key for report in reports.values() for key in report['flagged_edges']}
    categories, predicates = raw['thing_classes'] + raw['stuff_classes'], raw['predicate_classes']
    matches = {}
    for record in raw['data']:
        key = f"psg:{record['image_id']}"
        if key in flagged:
            graph = psg_graph(record, categories, predicates).model_dump()
            verified = profile([{'id': key, 'graph': graph}])['flagged_edges'].get(key, [])
            matches[key] = verified
    for report in reports.values():
        for key, edges in report['flagged_edges'].items():
            if edges != matches.get(key):
                raise ValueError(f'Cannot reproduce exported flagged edges from raw source for {key}')
    example = next(r for r in raw['data'] if str(r['image_id']) == '2380467')
    return {
        'cohorts': reports, 'flags_reproduced_from_raw': len(matches),
        'sample_raw': {'image_id': example['image_id'], 'subject_annotation': example['annotations'][5],
                       'raw_triplet': next(t for t in example['relations'] if t == [5, 21, 26]),
                       'labels': [categories[example['annotations'][5]['category_id']], predicates[26],
                                  categories[example['annotations'][21]['category_id']]]},
        'rule': {'vehicle_subjects': sorted(VEHICLES), 'animate_predicates': sorted(ANIMATE_ACTIONS)},
        'scope': 'Focused candidate-error screen of existing positive assertions. Rates apply only to this rule. '
                 'No original edges or labels are changed and no missing facts are counted as negatives.',
    }


if __name__ == '__main__':
    result = audit()
    atomic_json(OUTPUT/'psg_role_quality.json', result)
    print(json.dumps({k: {n:v for n,v in r.items() if n != 'flagged_edges'}
                      for k,r in result['cohorts'].items()}, indent=2))

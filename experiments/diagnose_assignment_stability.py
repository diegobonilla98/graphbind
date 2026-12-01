from pathlib import Path
import json
import os
import shutil
import torch
from graphbind.autoencoder_training import load_autoencoder
from graphbind.features import FeatureDataset
from graphbind.image_data import atomic_json, image_sha256
from graphbind.matching import match_graph
from graphbind.parser import GraphPrediction
from graphbind.partial_pretraining import SymbolPrior
from graphbind.pretraining_pilot import objective_step, pilot_batch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/pretraining_overfit_20261103_v6'


@torch.inference_mode()
def assignments(model, dataset, settings):
    records = []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(len(dataset)):
            row = dataset[i]
            h, boxes = model.parser.encode_states(pilot_batch(row, 'cuda'))
            objects, presence = model.parser.classify(h)
            prediction = GraphPrediction(objects, model.parser.attribute_head(h), h.new_empty(0), boxes, presence)
            match = match_graph(prediction, 0, row['example'].graph, model.vocabulary, True, 0, settings['matching_cost'])
            records.append({int(t): int(p) for p, t in zip(match.predicted.tolist(), match.target.tolist())})
    return records


def assignment_stability_audit(run: Path = RUN):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    settings = json.loads((run / 'config.json').read_text())
    output = run / 'assignment_stability'
    output.mkdir(exist_ok=True)
    snapshot = output / 'checkpoint.pt'
    shutil.copyfile(run / 'last.pt', snapshot)
    model, payload = load_autoencoder(snapshot, 'cuda')
    dataset = FeatureDataset(run / 'train.jsonl', settings.get('input_kind', 'pooled'))
    if len(dataset) > 24:
        raise ValueError('Assignment diagnostic is bounded to at most 24 complete records')
    optimizer = torch.optim.AdamW(model.parser.parameters(), lr=settings['learning_rate'], fused=True)
    optimizer.load_state_dict(payload['optimizer'])
    before = assignments(model, dataset, settings)
    model.train()
    for i in range(len(dataset)):
        objective_step(model, SymbolPrior(**settings['prior']), dataset[i], settings, optimizer)
    after = assignments(model, dataset, settings)
    records = [{'id': dataset.examples[i].id, 'nodes': len(a),
        'changed_slots': sum(a[t] != b[t] for t in a)} for i, (a, b) in enumerate(zip(before, after))]
    report = {'checkpoint_epoch': payload['epoch'], 'checkpoint_sha256': image_sha256(snapshot),
        'optimizer_steps_in_copy': len(dataset), 'records': records,
        'changed_slot_fraction': sum(r['changed_slots'] for r in records) / max(1, sum(r['nodes'] for r in records)),
        'scope': 'Annotation assignment turnover after one full diagnostic epoch in an isolated checkpoint copy; does not mutate the original run or measure graph permutation invariance'}
    atomic_json(output / 'report.json', report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    assignment_stability_audit()

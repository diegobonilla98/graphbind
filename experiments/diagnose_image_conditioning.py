from pathlib import Path
import json
import os
import torch
from graphbind.autoencoder_training import load_autoencoder
from graphbind.backbones import TokenBatch
from graphbind.features import FeatureDataset
from graphbind.discrete import hard_object_ids
from graphbind.image_data import atomic_json
from graphbind.matching import box_giou
from graphbind.symbolic_matching import partial_assignment

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/pretraining_pilot_20261103_v3'
OUTPUT = ROOT / 'runs/collapse_audit_20261103'
MAX_RECORDS = 24


def conditioning_audit(run: Path = RUN, output: Path = OUTPUT, split: str = 'val'):
    if split not in {'train', 'val'}:
        raise ValueError('Conditioning audit split must be train or val')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    settings = json.loads((run / 'config.json').read_text())
    model, payload = load_autoencoder(run / 'last.pt', 'cuda')
    model.eval()
    dataset = FeatureDataset(run / f'{split}.jsonl', settings.get('input_kind', 'pooled'))
    rows = [dataset[i] for i in range(min(MAX_RECORDS, len(dataset)))]
    if len({r['example'].source_group for r in rows}) < 2:
        raise ValueError('Image-swap controls require at least two different image families')
    inputs = [r['tokens'].to('cuda') for r in rows]
    mean = torch.stack(inputs).mean(0)
    results, states = [], []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i, row in enumerate(rows):
            graph = row['example'].graph
            for variant in ['correct', 'wrong_image', 'mean_image', 'zero']:
                wrong = (i + 7) % len(rows)
                while rows[wrong]['example'].source_group == row['example'].source_group:
                    wrong = (wrong + 1) % len(rows)
                values = inputs[i] if variant == 'correct' else inputs[wrong] if variant == 'wrong_image' else mean if variant == 'mean_image' else torch.zeros_like(mean)
                batch = TokenBatch(values[None], row['padding'][None].to('cuda'), values[None, 0])
                h, boxes = model.parser.encode_states(batch)
                objects, presence = model.parser.classify(h)
                decoded_objects = hard_object_ids(objects, presence)
                attributes = model.parser.attribute_head(h)
                assignment = partial_assignment(model.parser, h, boxes, objects, attributes, graph,
                    model.vocabulary, settings.get('matching_cost', 'legacy'), settings['chunk_rows'])
                pred, target = assignment.predicted.tolist(), assignment.target.tolist()
                classification, geometry, grounded = [], [], 0
                for p, t in zip(pred, target):
                    node = graph.nodes[t]
                    label = model.vocabulary.object_id(node.label)
                    classification.append(-objects[0, p].float().log_softmax(-1)[label])
                    if node.box:
                        predicted = boxes[0, p].float()
                        truth = predicted.new_tensor(node.box)
                        geometry.append((predicted - truth).abs().mean() + 1 - box_giou(predicted, truth))
                        intersection = (torch.minimum(predicted[2:], truth[2:]) - torch.maximum(predicted[:2], truth[:2])).clamp_min(0).prod()
                        union = (predicted[2:] - predicted[:2]).prod() + (truth[2:] - truth[:2]).prod() - intersection
                        grounded += int(bool(decoded_objects[0, p] == label) and float(intersection / union.clamp_min(1e-8)) >= .5)
                result = {'id': row['example'].id, 'variant': variant,
                    'classification_nll': float(torch.stack(classification).mean()),
                    'box_cost': float(torch.stack(geometry).mean()), 'grounded_nodes': grounded,
                    'predicted_nodes': int((decoded_objects != 0).sum())}
                results.append(result)
                if variant == 'correct':
                    states.append({'classes': objects[0, :, 1:].argmax(-1).cpu(), 'boxes': boxes[0].float().cpu()})
    summary = {v: {k: sum(r[k] for r in results if r['variant'] == v) / len(rows)
        for k in ['classification_nll', 'box_cost', 'grounded_nodes', 'predicted_nodes']} for v in ['correct', 'wrong_image', 'mean_image', 'zero']}
    pairs = [(i, j) for i in range(len(states)) for j in range(i)]
    agreement = sum(float((states[i]['classes'] == states[j]['classes']).float().mean()) for i, j in pairs) / len(pairs)
    box_difference = sum(float((states[i]['boxes'] - states[j]['boxes']).abs().mean()) for i, j in pairs) / len(pairs)
    report = {'run': str(run), 'split': split, 'checkpoint_epoch': payload['epoch'], 'summaries': summary,
        'mean_pairwise_conditional_slot_label_agreement': agreement, 'mean_pairwise_slot_box_l1': box_difference,
        'records': results, 'scope': 'Annotation-assisted unary matching under true/wrong/constant image controls. Slot statistics describe template bias, not permutation-invariant semantic graph identity. Wrong-image graphs are diagnostic controls, not negative relation labels.'}
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / (f'{run.name}.json' if split == 'val' else f'{run.name}_train.json'), report)
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, indent=2))
    return report


if __name__ == '__main__':
    conditioning_audit()

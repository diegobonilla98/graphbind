from pathlib import Path
import json
import os
import torch
from graphbind.autoencoder_training import load_autoencoder
from graphbind.features import FeatureDataset
from graphbind.discrete import hard_object_ids
from graphbind.image_data import atomic_json
from graphbind.symbolic_matching import partial_assignment
from graphbind.pretraining_pilot import PilotNotifications, pilot_batch

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/pretraining_pilot.json'


def audit_checkpoint(settings: dict | None = None, split: str = 'val', report_name: str | None = None):
    if split not in {'train', 'val'}:
        raise ValueError('Diagnostic split must be train or val')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    settings = settings or json.loads(CONFIG.read_text())
    output = Path(settings['output_dir'])
    model, payload = load_autoencoder(output / 'last.pt', 'cuda')
    model.eval()
    dataset = FeatureDataset(output / f'{split}.jsonl', settings.get('input_kind', 'pooled'))
    results = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(len(dataset)):
            row = dataset[i]
            graph = row['example'].graph
            h, boxes = model.parser.encode_states(pilot_batch(row, 'cuda'))
            objects, presence = model.parser.classify(h)
            attributes = model.parser.attribute_head(h)
            assignment = partial_assignment(model.parser, h, boxes, objects, attributes, graph,
                model.vocabulary, settings.get('matching_cost', 'legacy'), settings['chunk_rows'])
            identities = {graph.nodes[t].id: p for p, t in zip(assignment.predicted.tolist(), assignment.target.tolist())}
            predicted_classes = hard_object_ids(objects, presence)[0]
            correct, grounded = {}, {}
            for node in graph.nodes:
                slot = identities[node.id]
                correct[node.id] = bool(predicted_classes[slot] == model.vocabulary.object_id(node.label))
                overlap = 0.
                if node.box is not None:
                    prediction = boxes[0, slot].float()
                    target = prediction.new_tensor(node.box)
                    intersection = (torch.minimum(prediction[2:], target[2:]) - torch.maximum(prediction[:2], target[:2])).clamp_min(0).prod()
                    union = (prediction[2:] - prediction[:2]).prod() + (target[2:] - target[:2]).prod() - intersection
                    overlap = float(intersection / union.clamp_min(1e-8))
                grounded[node.id] = correct[node.id] and overlap >= .5
            record = {'id': row['example'].id, 'annotated_nodes': len(graph.nodes), 'predicted_nodes': int((predicted_classes != 0).sum()),
                'correctly_labeled_matched_nodes': sum(correct.values()), 'grounded_matched_nodes_iou50': sum(grounded.values()),
                'annotated_positive_edges': 0, 'head_positive_edges': 0, 'joint_label_positive_edges': 0,
                'joint_grounded_positive_edges_iou50': 0}
            for start in range(0, h.shape[1], settings['chunk_rows']):
                end = min(h.shape[1], start + settings['chunk_rows'])
                edges = [e for e in graph.edges if e.status == 'present' and start <= identities[e.source] < end]
                if not edges:
                    continue
                scores = model.parser.relation_rows(h, boxes, start, end, True)[0]
                for edge in edges:
                    positive = bool(scores[identities[edge.source] - start, identities[edge.target], model.vocabulary.predicate_id(edge.predicate)] > 0)
                    record['annotated_positive_edges'] += 1
                    record['head_positive_edges'] += int(positive)
                    record['joint_label_positive_edges'] += int(positive and correct[edge.source] and correct[edge.target])
                    record['joint_grounded_positive_edges_iou50'] += int(positive and grounded[edge.source] and grounded[edge.target])
            results.append(record)
    totals = {k: sum(r[k] for r in results) for k in results[0] if k != 'id'}
    denominator = max(1, totals['annotated_positive_edges'])
    report = {'checkpoint_epoch': payload['epoch'], 'split': split, 'records': results, 'totals': totals,
        'micro_conditional_edge_head_recall': totals['head_positive_edges'] / denominator,
        'micro_joint_label_edge_recall': totals['joint_label_positive_edges'] / denominator,
        'micro_joint_grounded_edge_recall_iou50': totals['joint_grounded_positive_edges_iou50'] / denominator,
        'scope': 'Recall on supplied partial positives under unary Hungarian matching; not precision, exhaustive annotation accuracy, or a standard SGG benchmark',
        'telemetry_clarification': 'Training annotated_edge_recall is an edge-head diagnostic conditioned on annotation-assisted slot assignment. It does not require correct active endpoint categories. This report adds those requirements and reports pooled counts.',
        'automatic_scaling_allowed': False}
    if report_name is not None and Path(report_name).name != report_name:
        raise ValueError('Audit report name must be a filename within the run directory')
    report['matching_cost'] = settings.get('matching_cost', 'legacy')
    atomic_json(output / (report_name or ('heldout_graph_audit.json' if split == 'val' else 'training_graph_audit.json')), report)
    notifications = PilotNotifications(output, settings['telegram'])
    notifications.send(f"GraphBind {output.name} {split} graph audit: {len(results)} partial records, {totals['annotated_positive_edges']} annotated positive edges. Conditional edge-head recall {report['micro_conditional_edge_head_recall']:.2%}; requiring correct endpoint labels {report['micro_joint_label_edge_recall']:.2%}; also requiring endpoint IoU>=0.5 {report['micro_joint_grounded_edge_recall_iou50']:.2%}. These are partial-positive diagnostics, not precision. No full-corpus scaling launched.")
    notifications.close()
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    audit_checkpoint()

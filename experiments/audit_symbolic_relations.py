from pathlib import Path
import json
import torch
from graphbind.autoencoder_training import load_autoencoder
from graphbind.backbones import TokenBatch
from graphbind.discrete import hard_object_ids
from graphbind.features import FeatureDataset
from graphbind.image_data import atomic_json, image_sha256
from graphbind.pretraining_pilot import pilot_batch
from graphbind.schema import Edge, Node, SceneGraph
from graphbind.symbolic_audit import symbolic_alignment

ROOT = Path(__file__).resolve().parents[1]
RUNS = [ROOT / 'runs' / name for name in ['pretraining_pilot_20261103_v3',
    'pretraining_calibration_20261103_v7', 'pretraining_calibration_20261103_v8']]
OUTPUT = ROOT / 'runs/symbolic_relations_20261103'
TRAIN_REFERENCE = ROOT / 'runs/pretraining_calibration_20261103_v7/train.jsonl'


@torch.inference_mode()
def predict_symbols(model, batch: TokenBatch, chunk_rows: int) -> SceneGraph:
    h, boxes = model.parser.encode_states(batch)
    logits, presence = model.parser.classify(h)
    classes = hard_object_ids(logits, presence)[0]
    active = classes != 0
    attrs = model.parser.attribute_head(h)[0] > 0
    slots = active.nonzero().flatten().tolist()
    ids = {s: f'n{i}' for i, s in enumerate(slots)}
    nodes = [Node(id=ids[s], label=model.vocabulary.objects[int(classes[s])],
        attributes=[model.vocabulary.attributes[a] for a in attrs[s].nonzero().flatten().tolist()]) for s in slots]
    edges = []
    for start in range(0, h.shape[1], chunk_rows):
        end = min(h.shape[1], start + chunk_rows)
        if not bool(active[start:end].any()):
            continue
        scores = model.parser.relation_rows(h, boxes, start, end, True)[0]
        legal = active[start:end, None] & active[None]
        legal &= torch.arange(start, end, device=h.device)[:, None] != torch.arange(h.shape[1], device=h.device)[None]
        for s, o, p in ((scores > 0) & legal[..., None]).nonzero().tolist():
            edges.append(Edge(source=ids[s + start], target=ids[o], predicate=model.vocabulary.predicates[p]))
    return SceneGraph(nodes=nodes, edges=edges)


def audit_run(run: Path, split: str, output: Path = OUTPUT, train_reference: Path | None = TRAIN_REFERENCE) -> dict:
    if split not in {'train', 'val'}:
        raise ValueError('Symbolic audit split must be train or val')
    settings = json.loads((run / 'config.json').read_text())
    model, payload = load_autoencoder(run / 'last.pt', 'cuda')
    model.eval()
    dataset = FeatureDataset(run / f'{split}.jsonl', settings.get('input_kind', 'pooled'))
    train_ids = {json.loads(line)['example']['id'] for line in train_reference.read_text().splitlines()} if train_reference else None
    indices = [i for i, e in enumerate(dataset.examples) if split != 'train' or train_ids is None or e.id in train_ids]
    rows = [dataset[i] for i in indices]
    if len({r['example'].source_group for r in rows}) < 2:
        raise ValueError('Symbolic image controls require at least two image families')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        graphs = [predict_symbols(model, pilot_batch(row, 'cuda'), settings['chunk_rows']) for row in rows]
        mean = torch.stack([r['tokens'].to('cuda') for r in rows]).mean(0)
        padding = rows[0]['padding'][None].to('cuda')
        mean_graph = predict_symbols(model, TokenBatch(mean[None], padding, mean[None, 0]), settings['chunk_rows'])
        zero = torch.zeros_like(mean)
        zero_graph = predict_symbols(model, TokenBatch(zero[None], padding, zero[None, 0]), settings['chunk_rows'])
    records = []
    output.mkdir(parents=True, exist_ok=True)
    graph_path = output / f'{run.name}_{split}_graphs.jsonl'
    with graph_path.open('w') as stream:
        for row, graph in zip(rows, graphs):
            stream.write(json.dumps({'id': row['example'].id, 'image_path': row['example'].image_path,
                'prediction': graph.model_dump(), 'annotation': row['example'].graph.symbols_only().model_dump()}) + '\n')
    for i, row in enumerate(rows):
        wrong = (i + 7) % len(rows)
        while rows[wrong]['example'].source_group == row['example'].source_group:
            wrong = (wrong + 1) % len(rows)
        for variant, graph in [('correct', graphs[i]), ('wrong_image', graphs[wrong]), ('mean_image', mean_graph), ('zero', zero_graph)]:
            aligned = symbolic_alignment(graph, row['example'].graph)
            records.append({'id': row['example'].id, 'variant': variant, **aligned})
    totals = {variant: {key: sum(r['counts'][key] for r in records if r['variant'] == variant)
        for key in records[0]['counts']} for variant in ['correct', 'wrong_image', 'mean_image', 'zero']}
    for values in totals.values():
        for numerator, denominator, key in [('matched_edges', 'supplied_edges', 'edge_recall'),
                ('matched_spatial_edges', 'supplied_spatial_edges', 'spatial_recall'),
                ('matched_directional_edges_without_reverse', 'supplied_directional_edges', 'directional_recall_without_reverse')]:
            values[key] = values[numerator] / max(1, values[denominator])
    report = {'run': str(run), 'split': split, 'checkpoint_epoch': payload['epoch'],
        'records_evaluated': len(rows), 'training_subset_reference': str(train_reference) if split == 'train' and train_reference else None,
        'checkpoint_sha256': image_sha256(run / 'last.pt'), 'totals': totals, 'records': records,
        'scope': 'Box-free symbolic graph reconstruction under one injective label-compatible mapping per image. Supplied positive recall only; extra predictions remain visible and are not assumed false. Approximate alignments are lower bounds, not exact Smatch or SGG benchmark scores.',
        'automatic_scaling': False}
    atomic_json(output / f'{run.name}_{split}.json', report)
    print(json.dumps({'run': run.name, 'split': split, 'totals': totals}), flush=True)
    return report


if __name__ == '__main__':
    torch.set_num_threads(4)
    for run in RUNS:
        for split in ['train', 'val']:
            audit_run(run, split)

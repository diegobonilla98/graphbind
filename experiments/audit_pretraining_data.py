from collections import Counter
from pathlib import Path
import json
import math
from graphbind.image_data import ImageGraphExample, atomic_json
from graphbind.schema import Vocabulary, normalized_label

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/pretraining/external_v1'


def audit(data: Path = DATA) -> dict:
    vocabulary = Vocabulary.load(data / 'vocabulary.json')
    vocabulary_sets = {k: set(getattr(vocabulary, k)) for k in ['objects', 'attributes', 'predicates']}
    maxima, split_groups, report = {}, {}, {}
    for split in ['train', 'val', 'test']:
        counts, oov, groups, max_nodes = Counter(), Counter(), set(), 0
        with (data / f'{split}.jsonl').open() as handle, (data / f'{split}_in_vocabulary.jsonl').open('w') as compatible:
            for line in handle:
                row = ImageGraphExample.model_validate_json(line)
                graph = row.graph
                groups.add(row.source_group)
                max_nodes = max(max_nodes, len(graph.nodes))
                counts['records'] += 1
                unknown = set()
                for node in graph.nodes:
                    if normalized_label(node.label) not in vocabulary_sets['objects']:
                        unknown.add('objects')
                    if any(normalized_label(a) not in vocabulary_sets['attributes'] for a in node.attributes):
                        unknown.add('attributes')
                    for a in node.attributes:
                        if a in {'delicious', 'tasty', 'beautiful', 'ugly'}:
                            counts['subjective_attribute_assertions'] += 1
                if any(normalized_label(e.predicate) not in vocabulary_sets['predicates'] for e in graph.edges):
                    unknown.add('predicates')
                for kind in unknown:
                    oov[kind] += 1
                if not unknown:
                    compatible.write(line)
                    counts['fully_in_vocabulary_records'] += 1
                if any(n.attributes_complete or n.absent_attributes for n in graph.nodes) or graph.nodes_complete or graph.edges_complete:
                    raise ValueError('External completeness/negative policy changed unexpectedly')
                labels = Counter(n.label for n in graph.nodes)
                counts['records_with_repeated_labels'] += int(any(n > 1 for n in labels.values()))
        split_groups[split] = groups
        maxima[split] = max_nodes
        report[split] = {**counts, 'records_with_oov': dict(oov), 'max_nodes': max_nodes}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if split_groups[a] & split_groups[b]:
            raise ValueError(f'Family leakage between {a} and {b}')
    max_nodes = math.ceil(max(maxima.values()) / 16) * 16
    configuration = {'train_path': str(data / 'features/train.jsonl'), 'val_path': str(data / 'features/val.jsonl'),
        'vocabulary_path': str(data / 'vocabulary.json'), 'output_dir': str(ROOT / 'runs/external_parser_pretraining'),
        'decoder_epochs': 0, 'parser_epochs': 3, 'joint_epochs': 0, 'batch_size': 1, 'input_kind': 'pooled',
        'device': 'cuda', 'amp': True, 'require_reviewed_validation': False,
        'model': {'backbone': 'siglip2', 'backbone_tuning': 'frozen', 'mode': 'strict',
            'max_nodes': max_nodes, 'dim': 128, 'heads': 4, 'parser_layers': 2, 'graph_layers': 2,
            'output_dim': 256, 'semantic_initialization': False}}
    atomic_json(data / 'parser_pretraining_config.json', configuration)
    result = {'splits': report, 'family_overlap': 0, 'train_vocabulary_only': True,
        'bounded_slot_baseline_capacity': max_nodes, 'training_started': False,
        'validation_view': 'Only complete records whose symbols all occur in the training vocabulary; originals remain unchanged. This is a restricted pretraining diagnostic, not a full held-out semantic benchmark.',
        'remaining_gates': ['Human review of examples and source quality', 'Real-device forward/backward capacity benchmark',
            'Semantic calibration against attribute/edge saturation under partial positive supervision',
            'Full feature extraction', 'Variable-size architecture/explicit migration before fine-tuning larger dense graphs']}
    atomic_json(data / 'audit.json', result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    audit()

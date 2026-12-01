import pytest
import torch
import json
from experiments.audit_pretraining_data import audit
from graphbind.image_data import ImageGraphExample
from graphbind.losses import graph_supervision
from graphbind.parser import GraphPrediction
from graphbind.pretraining_data import assign_families, fit_training_vocabulary, gqa_graph, paco_graph, psg_graph
from graphbind.schema import Node, SceneGraph


def test_gqa_repeated_instances_multiple_predicates_and_partial_gradients():
    objects = {str(i): {'name': 'giraffe', 'attributes': ['brown'], 'x': i, 'y': 0, 'w': 2, 'h': 3,
        'relations': [{'object': '2', 'name': 'left of'}, {'object': '2', 'name': 'near'}] if i == 1 else []} for i in [1, 2]}
    graph = gqa_graph({'objects': objects, 'width': 10, 'height': 10})
    assert len(graph.nodes) == 2 and len(graph.edges) == 2
    assert {(e.source, e.target) for e in graph.edges} == {('1', '2')}
    assert not graph.nodes_complete and not graph.edges_complete
    row = ImageGraphExample(id='a', image_path='unused', source_group='a', split='train', graph=graph)
    vocabulary = fit_training_vocabulary([row])
    prediction = GraphPrediction(torch.randn(1, 3, 3, requires_grad=True), torch.randn(1, 3, 1, requires_grad=True),
        torch.randn(1, 3, 3, 2, requires_grad=True), torch.zeros(1, 3, 4, requires_grad=True))
    loss, details = graph_supervision(prediction, [graph], vocabulary, False)
    loss.backward()
    assert details['known_edges'] == 2
    assert prediction.relations.grad.count_nonzero() == 2
    assert (prediction.relations.grad <= 0).all()
    assert all(n.box is None for n in graph.symbols_only().nodes)


def test_paco_preserves_unidentified_attributes_and_specific_part_ownership():
    image = {'width': 20, 'height': 20}
    categories = {1: {'name': 'bicycle', 'supercategory': 'OBJECT'}, 2: {'name': 'bicycle:wheel', 'supercategory': 'PART'}}
    annotations = [{'id': 10, 'obj_ann_id': 10, 'category_id': 1, 'bbox': [0, 0, 10, 10], 'attribute_ids': [0], 'unknown_color': 1},
        {'id': 11, 'obj_ann_id': 11, 'category_id': 1, 'bbox': [10, 0, 10, 10]},
        {'id': 12, 'obj_ann_id': 11, 'category_id': 2, 'bbox': [12, 4, 3, 3], 'attribute_ids': [0, 1]}]
    graph = paco_graph(image, annotations, categories, {0: {'name': 'red'}, 1: {'name': 'other(material)'}}, {0: 'color', 1: 'material'})
    assert len(graph.nodes) == 3
    assert graph.nodes[0].attributes == [] and graph.nodes[2].attributes == ['red']
    assert [(e.source, e.target, e.predicate) for e in graph.edges] == [('12', '11', 'part of')]
    assert all(not n.attributes_complete and not n.absent_attributes for n in graph.nodes)
    annotations[2]['obj_ann_id'] = 99
    with pytest.raises(ValueError, match='endpoint'):
        paco_graph(image, annotations, categories, {0: {'name': 'red'}, 1: {'name': 'other(material)'}}, {0: 'color', 1: 'material'})


def test_psg_uses_ordered_segment_indices_and_retains_background():
    record = {'width': 20, 'height': 20, 'segments_info': [{'category_id': 0}, {'category_id': 1}],
        'annotations': [{'category_id': 0, 'bbox': [1, 1, 3, 4]}, {'category_id': 1, 'bbox': [0, 0, 20, 20]}],
        'relations': [[0, 1, 0], [0, 1, 1], [0, 1, 0]]}
    graph = psg_graph(record, ['person', 'grass'], ['standing on', 'touching'])
    assert len(graph.nodes) == 2 and len(graph.edges) == 2
    assert graph.nodes[1].label == 'grass'
    assert graph.edges[0].source == '0' and graph.edges[0].target == '1'
    record['segments_info'][0]['category_id'] = 1
    with pytest.raises(ValueError, match='alignment'):
        psg_graph(record, ['person', 'grass'], ['standing on', 'touching'])


def test_global_families_detect_conflicting_locks_and_official_holdouts():
    rows = [{'canonical': 'a', 'image_sha256': 'same', 'difference_hash': '0000000000000000', 'locked_split': 'train'},
        {'canonical': 'b', 'image_sha256': 'same', 'difference_hash': '0000000000000000', 'official_split': 'test'},
        {'canonical': 'c', 'image_sha256': 'other', 'difference_hash': 'ffffffffffffffff', 'official_split': 'val'}]
    families = assign_families(rows, 5)
    assert families['a']['quarantined'] and families['b']['quarantined']
    assert families['a']['source_group'] == families['b']['source_group']
    assert families['c']['split'] == 'val' and not families['c']['quarantined']
    rows[1]['image_sha256'] = 'different_bytes'
    rows[1]['difference_hash'] = '0000000000000001'
    assert assign_families(rows, 5)['a']['quarantined']


def test_vocabulary_excludes_evaluation_labels():
    rows = [ImageGraphExample(id=s, image_path='unused', source_group=s, split=s,
        graph=SceneGraph(nodes=[Node(id='a', label=label)])) for s, label in [('train', 'dog'), ('val', 'giraffe'), ('test', 'elephant')]]
    vocabulary = fit_training_vocabulary(rows)
    assert vocabulary.objects == ('<null>', '<unknown>', 'dog')


def test_audit_keeps_original_oov_graphs_and_exports_explicit_validation_view(tmp_path):
    rows = [ImageGraphExample(id=s, image_path='unused', source_group=s, split=s,
        graph=SceneGraph(nodes=[Node(id='a', label=label)]), provenance={'dataset': 'gqa'})
        for s, label in [('train', 'dog'), ('val', 'giraffe'), ('test', 'dog')]]
    for row in rows:
        (tmp_path / f'{row.split}.jsonl').write_text(row.model_dump_json() + '\n')
    fit_training_vocabulary(rows).save(tmp_path / 'vocabulary.json')
    before = (tmp_path / 'val.jsonl').read_bytes()
    result = audit(tmp_path)
    assert (tmp_path / 'val.jsonl').read_bytes() == before
    assert (tmp_path / 'val_in_vocabulary.jsonl').read_text() == ''
    assert result['splits']['val']['records_with_oov'] == {'objects': 1}

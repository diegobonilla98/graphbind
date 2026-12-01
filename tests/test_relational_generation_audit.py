import torch
from types import SimpleNamespace
from graphbind.latent_graph_lm import GraphSampleError
from graphbind.relational_evaluation import actual_predictions
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import Edge, Node, SceneGraph
import pytest
from graphbind.relational_generation_audit import label_predicate_mask, loss_partition, decode_consistency_metrics


def test_semantic_partition_exposes_errors_hidden_by_easy_structure_tokens():
    text = '{"id":"n0","label":"cow","attributes":[],"predicate":"holding"}'
    offsets = [(i, i+1) for i in range(len(text))]
    mask = label_predicate_mask(text, offsets)
    assert mask[text.index('cow')] and mask[text.index('holding')]
    assert not mask[text.index('n0')] and not mask[text.index('attributes')]
    logp = torch.where(mask, -torch.ones(len(text))*3, -torch.ones(len(text))*.01)
    scores = loss_partition(logp, mask)
    assert scores['label_predicate_ce'] > 2.99
    assert scores['all_token_ce'] < 1.5 and scores['other_token_ce'] < .011


def test_duplicate_source_scopes_reuse_deterministic_generation_failure(tmp_path, monkeypatch):
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise GraphSampleError('unfinished inventory')
    model = SimpleNamespace(learned_state=lambda: {}, contract=NativeFeatureContract(), vocabulary_checksum='ontology',
        generate_graph=fail, controller=SimpleNamespace(last_generation={'text': '{"nodes":[', 'tokens': [1, 2]}))
    monkeypatch.setattr('graphbind.relational_evaluation.feature_for', lambda *args: SimpleNamespace(image_sha256='same-image'))
    rows = [{'id': f'{source}:same', 'source_group': 'family',
        'graph': {'nodes': []}, 'provenance': {'dataset': source, 'image_sha256': 'same-image'}} for source in ['gqa', 'psg']]
    summary = actual_predictions(model, rows, tmp_path, 'spatial', tmp_path/'predictions', 1024)
    assert len(calls) == 1 and summary['failed'] == 2 and summary['valid'] == 0
    assert summary['records'][1]['source'] == 'psg'
    assert summary['records'][1]['reused_same_image_graph'] is True
    assert summary['records'][1]['raw_text'] == '{"nodes":['
    assert summary['records'][1]['generated_tokens'] == 2
    with pytest.raises(ValueError,match='generation contract'):
        actual_predictions(model,rows,tmp_path,'spatial',tmp_path/'predictions',2048)


def test_decode_comparison_ignores_global_logit_offsets_but_detects_changed_distribution():
    expected = torch.tensor([[4.,1.,0.],[0.,5.,1.]])
    same = decode_consistency_metrics(expected,expected+7)
    assert same['top1_agreement']==1 and abs(same['mean_distribution_kl_nats'])<1e-6
    changed = decode_consistency_metrics(expected,expected.flip(-1))
    assert changed['top1_agreement']<1 and changed['mean_distribution_kl_nats']>.1


@pytest.mark.parametrize('controlled',[False,True])
def test_failed_images_remain_in_positive_coverage_and_controlled_recall(tmp_path,monkeypatch,controlled):
    graph = SceneGraph(nodes=[Node(id='a',label='person'),Node(id='b',label='cup')],
        edges=[Edge(source='a',target='b',predicate='holding')])
    def generate(features,*args,**kwargs):
        if features.image_sha256=='bad':raise GraphSampleError('unfinished')
        return graph,SimpleNamespace(tokens=[1])
    values=torch.ones(4,1,2)
    model=SimpleNamespace(learned_state=lambda:{},contract=NativeFeatureContract(tokens=1,channels=2),
        vocabulary_checksum='ontology',generate_graph=generate,spatial_mean=torch.zeros_like(values),
        reconstruct=lambda *args:torch.zeros_like(values),normalized_mse=lambda a,b,*args:(a-b).square().mean(),
        controller=SimpleNamespace(device=torch.device('cpu'),last_generation={'text':'unfinished','tokens':[1]}))
    monkeypatch.setattr('graphbind.relational_evaluation.feature_for',lambda row,*args:
        SimpleNamespace(image_sha256=row['id'],values=lambda arm:values))
    rows=[]
    for key in ['good','bad']:
        provenance={'dataset':'procedural_controlled_only' if controlled else 'gqa','image_sha256':key}
        if controlled:provenance['complete_relation_scope']=['holding']
        rows.append({'id':key,'source_group':key,'image_path':'missing.jpg','graph':graph.model_dump(),'provenance':provenance})
    result=actual_predictions(model,rows,tmp_path,'spatial',tmp_path/'predictions',1024)
    assert result['positive_edge_coverage']==.5 and result['positive_edge_coverage_on_valid_graphs']==1
    assert result['supplied_positive_edges_all_attempted']==2
    if controlled:
        assert result['controlled_scoped_metrics']['recall']==.5
        assert result['controlled_scoped_metrics']['true_edges']==2
    else:assert 'controlled_scoped_metrics' not in result


def test_prediction_cache_separates_indexed_parser_from_same_object_weights(tmp_path):
    model = SimpleNamespace(learned_state=lambda: {}, contract=NativeFeatureContract(),
                            vocabulary_checksum='ontology')
    destination = tmp_path / 'predictions'
    actual_predictions(model, [], tmp_path, 'spatial', destination, 768)
    model.indexed_format = object()
    model.checkpoint_identity = lambda: {
        'parser_format': 'indexed_graph_v1', 'parser_prompt_checksum': 'indexed prompt',
        'symbol_schema_checksum': 'indexed schema',
    }
    with pytest.raises(ValueError, match='generation contract'):
        actual_predictions(model, [], tmp_path, 'spatial', destination, 768)
    actual_predictions(model, [], tmp_path, 'spatial', tmp_path/'indexed', 768)


def test_annotation_manifest_and_decoder_failure_are_separate_from_generation(tmp_path, monkeypatch):
    graph = SceneGraph(nodes=[Node(id='a',label='person'),Node(id='b',label='cup')],
                       edges=[Edge(source='a',target='b',predicate='holding')])
    values = torch.ones(4,1,2)
    attempts = []

    def decode(*args, **kwargs):
        attempts.append(1)
        return graph, SimpleNamespace(tokens=[1,2])

    def fail_reconstruction(*args):
        raise GraphSampleError('graph exceeds reconstructor context')

    model = SimpleNamespace(learned_state=lambda:{},contract=NativeFeatureContract(tokens=1,channels=2),
        vocabulary_checksum='ontology',generate_graph=decode,spatial_mean=torch.zeros_like(values),
        reconstruct=fail_reconstruction,normalized_mse=lambda a,b,*args:(a-b).square().mean(),
        controller=SimpleNamespace(device=torch.device('cpu'),last_generation={'text':'complete'}))
    monkeypatch.setattr('graphbind.relational_evaluation.feature_for',lambda *args:
        SimpleNamespace(image_sha256='same-image',values=lambda arm:values))
    rows = [{'id':f'{scope}:same','source_group':'same-family','image_path':'missing.jpg',
             'provenance':{'dataset':scope,'image_sha256':'same-image'}, 'graph':graph.model_dump()}
            for scope in ('gqa','psg')]
    directory = tmp_path/'predictions'
    result = actual_predictions(model,rows,tmp_path,'spatial',directory,768)
    assert len(attempts) == 1 and result['valid'] == 2 and result['failed'] == 0
    assert result['reconstruction_failed'] == 2 and result['reconstructed'] == 0
    assert result['positive_edge_coverage'] == 1 and result['fve_valid_graphs_only'] is None
    assert result['records'][0]['reconstruction_error'] == 'graph exceeds reconstructor context'
    revised = [rows[0] | {'graph':{'nodes':[]}}, rows[1]]
    with pytest.raises(ValueError, match='evaluation manifest'):
        actual_predictions(model,revised,tmp_path,'spatial',directory,768)

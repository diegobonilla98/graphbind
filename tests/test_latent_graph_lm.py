from pathlib import Path
import hashlib
import json
import pytest
import torch
from graphbind.graph_descriptions import graph_descriptions
from graphbind.latent_graph_lm import GraphContextFeatures, GraphContextReadout, VisualLatents, parse_graph_json
from graphbind.schema import Edge, Node, SceneGraph
from graphbind.latent_graph_policy import reconstruction_policy_objective


def binding_graph(shared: bool) -> SceneGraph:
    return SceneGraph(nodes=[Node(id='a', label='person'), Node(id='b', label='person'),
        Node(id='hat', label='hat'), Node(id='cup', label='cup')], edges=[
        Edge(source='a', predicate='wearing', target='hat'),
        Edge(source='a' if shared else 'b', predicate='holding', target='cup')])


class FrozenTextFixture:
    revision = 'fixture-frozen-weights'

    def describe_vectors(self, texts: list[str]) -> torch.Tensor:
        values = [torch.tensor(list(hashlib.sha256(text.encode()).digest()), dtype=torch.float32) - 128 for text in texts]
        return torch.nn.functional.normalize(torch.stack(values), dim=-1)


def test_identity_free_facts_lose_cross_fact_binding_but_neighborhoods_keep_it(tmp_path):
    shared, separate = binding_graph(True), binding_graph(False)
    assert graph_descriptions(shared, 'facts') == graph_descriptions(separate, 'facts')
    assert graph_descriptions(shared, 'neighborhoods') != graph_descriptions(separate, 'neighborhoods')
    encoder = GraphContextFeatures(FrozenTextFixture(), tmp_path / 'features.pt')
    torch.testing.assert_close(encoder(shared, 'facts'), encoder(separate, 'facts'), atol=0, rtol=0)
    assert not torch.equal(encoder(shared), encoder(separate))


@pytest.mark.parametrize('mode', ['objects', 'facts', 'neighborhoods'])
def test_graph_text_features_ignore_ids_order_and_external_grounding(tmp_path, mode):
    graph = binding_graph(True)
    ids = {n.id: f'arbitrary_{i}' for i, n in enumerate(reversed(graph.nodes))}
    changed = SceneGraph(nodes=[n.model_copy(update={'id': ids[n.id], 'box': (.1, .1, .9, .9)}) for n in reversed(graph.nodes)],
        edges=[e.model_copy(update={'source': ids[e.source], 'target': ids[e.target]}) for e in reversed(graph.edges)])
    assert graph_descriptions(graph, mode) == graph_descriptions(changed, mode)
    encoder = GraphContextFeatures(FrozenTextFixture(), tmp_path / 'features.pt')
    original = encoder(graph, mode)
    torch.testing.assert_close(original, encoder(changed, mode), atol=0, rtol=0)
    torch.testing.assert_close(original, encoder(SceneGraph.model_validate_json(graph.model_dump_json()), mode), atol=0, rtol=0)
    assert all('arbitrary_' not in text for text in graph_descriptions(changed, mode))


def test_directed_roles_and_all_unidentified_nodes_are_retained():
    graph = SceneGraph(nodes=[Node(id='x', label='giraffe', attributes=['tall']),
        Node(id='y', label='giraffe', attributes=['small']), Node(id='u', label='unknow')], edges=[
        Edge(source='x', predicate='left of', target='y'), Edge(source='x', predicate='near', target='y')])
    reverse = graph.model_copy(update={'edges': [e.model_copy(update={'source': e.target, 'target': e.source}) for e in graph.edges]})
    assert graph_descriptions(graph) != graph_descriptions(reverse)
    contexts = graph_descriptions(graph)
    assert len(contexts) == 3 and sum('unknow' in text for text in contexts) == 1
    assert sum('left of' in text for text in contexts) == 2
    assert sum('near' in text for text in contexts) == 2


def test_generated_graph_keeps_unknown_instances_and_rejects_non_symbol_fields():
    raw = {'nodes': [{'id': 'x', 'label': 'unknown', 'attributes': []},
        {'id': 'y', 'label': 'unknown', 'attributes': []}], 'edges': []}
    graph = parse_graph_json(json.dumps(raw))
    assert [n.label for n in graph.nodes] == ['unknow', 'unknow']
    raw['nodes'][0]['box'] = [0, 0, 1, 1]
    with pytest.raises(ValueError, match='only identity references'):
        parse_graph_json(json.dumps(raw))
    with pytest.raises(ValueError):
        parse_graph_json('{"nodes":[{"id":"x"')


def test_context_feature_cache_roundtrips_and_checks_frozen_revision(tmp_path):
    path = tmp_path / 'cache.pt'
    encoder = GraphContextFeatures(FrozenTextFixture(), path)
    expected = encoder(binding_graph(True))
    encoder.save()
    loaded = GraphContextFeatures(FrozenTextFixture(), path)
    torch.testing.assert_close(loaded(binding_graph(True)), expected, atol=0, rtol=0)
    payload = torch.load(path, weights_only=True)
    payload['identity']['revision'] = 'different'
    torch.save(payload, path)
    with pytest.raises(ValueError, match='revision/encoding'):
        GraphContextFeatures(FrozenTextFixture(), path)


def test_ridge_graph_readout_learns_a_nonconstant_heldout_mapping():
    generator = torch.Generator().manual_seed(17)
    features = torch.randn(48, 10, generator=generator)
    transform = torch.randn(10, 4, generator=generator)
    targets = features @ transform + 3
    model = GraphContextReadout(10, 4)
    model.fit_ridge(features[:32], targets[:32], 1e-6)
    prediction = model.readout((features[32:] - model.mean) / model.scale)
    error = (prediction - targets[32:]).square().mean()
    constant = (targets[:32].mean(0) - targets[32:]).square().mean()
    assert error < constant * 1e-4


def test_visual_controls_retain_native_structure_without_mutating_original():
    latents = VisualLatents({'input_ids': torch.ones(1, 3, dtype=torch.long)}, torch.randn(6, 8),
        [torch.randn(6, 8) for _ in range(3)], 'revision', 'image', 'prompt', 2)
    original = latents.pooled.clone()
    pooled = latents.controlled('pooled')
    torch.testing.assert_close(pooled.pooled[0], pooled.pooled[-1], atol=0, rtol=0)
    assert len(pooled.deepstack) == 3
    assert not latents.controlled('zero').pooled.any()
    torch.testing.assert_close(latents.pooled, original, atol=0, rtol=0)


def test_objects_ablation_cannot_hide_relational_information_in_edge_count(tmp_path):
    graph = binding_graph(True)
    encoder = GraphContextFeatures(FrozenTextFixture(), tmp_path / 'features.pt')
    torch.testing.assert_close(encoder(graph, 'objects'),
        encoder(graph.model_copy(update={'edges': []}), 'objects'), atol=0, rtol=0)


def test_sequence_kl_policy_gradient_matches_exact_discrete_expectation():
    theta = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
    logq = torch.stack([theta, theta * 0]).log_softmax(0)
    logref = torch.tensor([.3, .7], dtype=torch.float64).log()
    costs = torch.tensor([.2, 1.4], dtype=torch.float64)
    beta = .13
    exact = (logq.exp() * costs).sum() + beta * (logq.exp() * (logq - logref)).sum()
    target = torch.autograd.grad(exact, theta, retain_graph=True)[0]
    estimated = theta.detach() * 0
    for a in range(2):
        for b in range(2):
            loss, _ = reconstruction_policy_objective(costs[[a, b]],
                [logq[a:a + 1], logq[b:b + 1]], [logref[a:a + 1], logref[b:b + 1]], beta)
            gradient = torch.autograd.grad(loss, theta, retain_graph=True)[0]
            estimated += (logq[a] + logq[b]).exp().detach() * gradient
    torch.testing.assert_close(estimated, target, atol=1e-10, rtol=1e-10)

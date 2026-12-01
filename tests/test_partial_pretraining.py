from copy import deepcopy
import pytest
import torch
from graphbind.pretraining_pilot import telegram_credentials
from graphbind.backbones import TokenBatch
from graphbind.partial_pretraining import SymbolPrior, bernoulli_prior_kl, initialize_symbol_prior, partial_objective
from graphbind.parser import GraphParser, pair_geometry


def test_relation_rows_preserve_all_dense_scores_and_gradients(tiny_config, vocabulary):
    torch.manual_seed(8)
    parser = GraphParser(12, tiny_config, vocabulary)
    h = torch.randn(2, 4, 32, requires_grad=True)
    boxes = torch.rand(2, 4, 4)
    subject = parser.subject(h)[:, :, None].expand(-1, -1, 4, -1)
    target = parser.object_role(h)[:, None].expand(-1, 4, -1, -1)
    expected = parser.relation_head(torch.cat([subject, target, subject * target, subject - target, pair_geometry(boxes)], -1))
    streamed = torch.cat([parser.relation_rows(h, boxes, i, i + 1, True) for i in range(4)], 1)
    torch.testing.assert_close(expected, streamed)
    torch.testing.assert_close(torch.autograd.grad(expected.square().sum(), h, retain_graph=True)[0],
        torch.autograd.grad(streamed.square().sum(), h)[0])


@pytest.mark.parametrize('scope', ['all_slots', 'expected_active'])
def test_partial_chunk_loss_matches_unchunked_checkpoint_backward(tiny_config, vocabulary, graph, scope):
    graph = graph.model_copy(update={'nodes_complete': False})
    torch.manual_seed(3)
    parser = GraphParser(12, tiny_config, vocabulary)
    initialize_symbol_prior(parser, vocabulary, SymbolPrior())
    other = deepcopy(parser)
    batch = TokenBatch(torch.randn(1, 2, 12), torch.zeros(1, 2, dtype=torch.bool), torch.randn(1, 12))
    before = graph.model_dump()
    first, a = partial_objective(parser, batch, graph, vocabulary, SymbolPrior(scope=scope), 4, False)
    second, b = partial_objective(other, batch, graph, vocabulary, SymbolPrior(scope=scope), 1, True)
    torch.testing.assert_close(first, second)
    first.backward()
    second.backward()
    for p, q in zip(parser.parameters(), other.parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=2e-5)
    assert a['annotated_nodes'] == 2 and b['annotated_edges'] == 2
    assert a['evaluated_relation_pairs'] == b['evaluated_relation_pairs'] == 12
    assert a['truncated_edges'] == a['truncated_nodes'] == 0
    assert graph.model_dump() == before


def test_kl_prior_blocks_all_positive_solution_without_absent_targets():
    logits = torch.full((20,), 9., requires_grad=True)
    positive_loss = -torch.nn.functional.logsigmoid(logits[:1]).mean()
    assert torch.autograd.grad(positive_loss, logits, retain_graph=True)[0][1:].count_nonzero() == 0
    prior = bernoulli_prior_kl(logits[1:], .005).mean()
    total = positive_loss + prior
    gradient = torch.autograd.grad(total, logits)[0]
    assert gradient[0] < 0 and (gradient[1:] > 0).all()
    below_prior = torch.tensor(-20., requires_grad=True)
    assert torch.autograd.grad(bernoulli_prior_kl(below_prior, .005), below_prior)[0] < 0
    with pytest.raises(ValueError, match='absent-label'):
        bernoulli_prior_kl(logits, 0.)


def test_prior_is_explicit_ablation_and_requires_partial_scopes(tiny_config, vocabulary, graph):
    parser = GraphParser(12, tiny_config, vocabulary)
    batch = TokenBatch(torch.randn(1, 1, 12), torch.zeros(1, 1, dtype=torch.bool), torch.randn(1, 12))
    with pytest.raises(ValueError, match='complete annotation'):
        partial_objective(parser, batch, graph, vocabulary, SymbolPrior())
    partial = graph.model_copy(update={'nodes_complete': False})
    _, metrics = partial_objective(parser, batch, partial, vocabulary, SymbolPrior(mode='positive_only'), 2)
    assert metrics['prior_penalty'] == 0
    with pytest.raises(ValueError, match='truncation'):
        parser.queries = torch.nn.Parameter(parser.queries[:1].clone())
        partial_objective(parser, batch, partial, vocabulary, SymbolPrior())


def test_telegram_reads_existing_declare_format_without_executing_shell(tmp_path, monkeypatch):
    monkeypatch.delenv('TELEGRAM_BOT_TOKEN', raising=False)
    monkeypatch.delenv('TELEGRAM_CHAT_ID', raising=False)
    path = tmp_path / 'telegram.env'
    path.write_text('declare -x TELEGRAM_BOT_TOKEN="dummy-test-token"\nexport TELEGRAM_CHAT_ID="123"\n')
    assert telegram_credentials(path) == {'bot_token': 'dummy-test-token', 'chat_id': '123'}

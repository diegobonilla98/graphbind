import pytest
import torch

from experiments.train_nla_natural import Target
from graphbind.nla_graph import compact_graph, parse_message


def test_open_graph_round_trip_and_order():
    first = parse_message('{"n":[["person",["Red","left"]],["orb",[]]],"e":[[0,"pushing",1]]}')
    second = parse_message('{"n":[["orb",[]],["person",["left","red"]]],"e":[[1,"pushing",0]]}')
    assert compact_graph(first) == compact_graph(second)
    assert compact_graph(parse_message(compact_graph(first))) == compact_graph(first)


@pytest.mark.parametrize('text', [
    '{"n":[["person",[]]],"e":[[0,"pushing",1]]}',
    '{"n":[["person",[]]],"e":[[0,"watching",0]]}',
    '{"n":[["person",[]]],"e":[],"embedding":[0.1]}',
    '{"n":[["person",["012"]]],"e":[]}',
    '{"n":[["person",[]]],"e":[[true,"pushing",1]]}',
])
def test_private_or_invalid_graphs_are_rejected(text):
    with pytest.raises(ValueError):
        parse_message(text)


def test_subspace_cost_counts_full_field_residual():
    rng = torch.Generator().manual_seed(19)
    training = torch.randn(5, 4, 3, generator=rng)
    evaluation = torch.randn(3, 4, 3, generator=rng)
    target = Target(training)
    coords, _, orth = target.encode(evaluation)
    prediction = torch.randn(coords.shape, generator=rng)
    materialized = (target.decode(prediction)-evaluation.flatten(1)).square().sum(1) / target.scale**2
    torch.testing.assert_close((prediction-coords).square().sum(1)+orth, materialized)


def test_line_wire_preserves_graph_without_numeric_decoder_metadata():
    from graphbind.nla_graph import parse_lines
    lines = 'N | dog | brown | left\nN | person | yellow shirt\nE | 0 | walking beside | 1'
    expected = '{"n":[["dog",["brown","left"]],["person",["yellow shirt"]]],"e":[[0,"walking beside",1]]}'
    assert compact_graph(parse_lines(lines)) == compact_graph(parse_message(expected))
    with pytest.raises(ValueError):
        parse_lines(lines.replace('| 1', '| 2'))

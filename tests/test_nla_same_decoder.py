import json

import pytest
import torch

from experiments.probe_nla_same_decoder import lock_inventory, scored_case
from graphbind.nla_graph import parse_message


def test_wrong_binding_uses_identical_inventory_serialization():
    graph = parse_message('{"n":[["cup",[]],["person",["red"]],["person",["blue"]]],"e":[[1,"holding",0]]}')
    full, empty, wrong = map(json.loads, lock_inventory(
        graph, [(('1','holding','0'),('2','holding','0'))]))
    assert full['nodes'] == empty['nodes'] == wrong['nodes']
    assert empty['edges'] == []
    assert full['edges'] == [{'source':'n2','predicate':'holding','target':'n0'}]
    assert wrong['edges'] == [{'source':'n1','predicate':'holding','target':'n0'}]


def test_edge_increment_is_measured_against_common_inventory_prediction():
    mean = torch.zeros(2,3)
    inventory = torch.ones_like(mean)
    truth = 3*inventory
    values = {'inventory':inventory,'right':4*inventory,'wrong':-inventory}
    rows = scored_case([{'graph':'right','bag':'inventory','foil':'wrong'}],
                       [{'id':'a','family':'f'}],truth[None],values,mean,.5,1.)
    row = rows[0]
    assert row['graph'] < row['bag'] < row['foil']
    for arm, parts in row['edge_updates'].items():
        assert parts['gain_over_inventory'] == pytest.approx(row['bag']-row[arm])

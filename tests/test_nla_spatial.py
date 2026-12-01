import pytest
import torch

from experiments.probe_nla_spatial import replace_edges
from graphbind.nla_graph import parse_message
from graphbind.nla_spatial import SpatialRidge, pack_field, unpack_field


def test_spatial_tile_round_trip_has_declared_raster_order():
    field = torch.arange(144).reshape(1,144,1)
    tiles = pack_field(field)
    assert tiles[0,1,:4].tolist() == [4,5,6,7]
    assert tiles[0,3,:4].tolist() == [48,49,50,51]
    assert torch.equal(unpack_field(tiles),field)


def test_spatial_readout_retains_distinct_tiles_without_changing_target_shape():
    rng = torch.Generator().manual_seed(12)
    features = torch.randn(7,9,4,generator=rng)
    values = pack_field(torch.randn(7,144,2,generator=rng))
    model = SpatialRidge.fit(features,values,torch.ones(7,dtype=torch.bool),1.)
    output = unpack_field(model.predict_tiles(features[:2]))
    assert output.shape == (2,144,2)
    assert not torch.equal(output[:,0],output[:,48])
    model.scale = 0.
    torch.testing.assert_close(model.predict_tiles(features[:2]),values.mean(0).expand(2,-1,-1))


def test_verified_wrong_binding_changes_only_selected_endpoint():
    graph = parse_message('{"n":[["person",["red"]],["person",["blue"]],["cup",[]]],"e":[[0,"holding",2]]}')
    foil = replace_edges(graph,[(('0','holding','2'),('1','holding','2'))])
    assert foil.nodes == graph.nodes
    assert foil.edges[0].predicate == 'holding'
    assert foil.edges[0].source == '1'
    with pytest.raises(ValueError):
        replace_edges(graph,[(('0','holding','2'),('1','watching','2'))])

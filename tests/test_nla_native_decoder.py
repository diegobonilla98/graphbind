import torch

from graphbind.nla_native_decoder import SpatialGraphReadout, spatial_regions


def test_spatial_regions_preserve_raster_alignment():
    fields = torch.arange(144.).reshape(1, 144, 1)
    observed = spatial_regions(fields)
    assert observed.shape == (1, 3, 3, 1)
    for y in range(3):
        for x in range(3):
            tile = fields.reshape(12, 12)[y*4:y*4+4, x*4:x*4+4]
            assert observed[0, y, x, 0] == tile.mean()


def test_graph_attention_starts_as_identity_and_ignores_padding():
    torch.manual_seed(47)
    head = SpatialGraphReadout(16, 4, 8, cross_width=6)
    patches = torch.randn(2, 4, 16)
    graph = torch.randn(2, 5, 16)
    mask = torch.tensor([[True, True, False, False, False],
                         [True, True, True, True, False]])
    assert torch.equal(head(patches, graph, mask), head.projection(head.norm(patches)))
    with torch.no_grad():
        torch.nn.init.normal_(head.cross['output'][-1].weight)
    altered = torch.where(mask[..., None], graph, torch.full_like(graph, 1000.))
    y = head(patches, graph, mask)
    torch.testing.assert_close(y, head(patches, altered, mask))
    y.square().mean().backward()
    assert head.cross['value'].weight.grad.abs().sum() > 0

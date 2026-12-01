import pytest
import torch

from experiments.probe_nla_spatial_bands import BANDS, band_gain, projected_terms, spatial_bands


def test_spatial_bands_reconstruct_field_and_are_orthogonal():
    field = torch.randn(144,7,dtype=torch.float64,generator=torch.Generator().manual_seed(19))
    bands = spatial_bands(field)
    torch.testing.assert_close(sum(bands.values()).reshape_as(field),field)
    for i,name in enumerate(BANDS):
        for other in BANDS[i+1:]:
            assert float((bands[name]*bands[other]).sum()) == pytest.approx(0.,abs=1e-12)


def test_band_gain_matches_full_materialized_prediction():
    rng = torch.Generator().manual_seed(21)
    residual = torch.randn(144,4,dtype=torch.float64,generator=rng)
    update = torch.randn(144,4,dtype=torch.float64,generator=rng)
    scales = dict(zip(BANDS,[.2,1.1,0.],strict=True))
    estimate = band_gain(projected_terms(residual,update,144.),scales)
    corrected = sum(scales[k]*v for k,v in spatial_bands(update).items()).reshape_as(residual)
    exact = float((residual.square().sum()-(residual-corrected).square().sum())/144.)
    assert estimate == pytest.approx(exact,abs=1e-12)


def test_equal_norm_ablation_compares_directions_even_with_different_original_norms():
    from experiments.probe_nla_equal_edge_norm import equal_energy_loss
    weak = {'edge_energy': 1., 'alignment': .5}
    scaled_copy = {'edge_energy': 9., 'alignment': 1.5}
    assert equal_energy_loss(2.,weak,.2) == pytest.approx(equal_energy_loss(2.,scaled_copy,.2))
    assert equal_energy_loss(2.,{'edge_energy':0.,'alignment':0.},.2) == 2.

import torch

from experiments.probe_natural_frozen_graph_readout import direct_errors
from experiments.probe_natural_spatial_column_readout import trained_residual_scale
from experiments.probe_psg_spatial_factors import errors, residual_gram


def test_wide_gram_agrees_with_direct_native_shape_arithmetic():
    generator = torch.Generator().manual_seed(794)
    rows = torch.randn(8,200_000,generator=generator)
    weights = torch.randn(3,5,generator=generator,dtype=torch.float64)*.1
    train, held = torch.arange(5),torch.arange(5,8)
    reference = direct_errors(weights,rows,train,held).double()
    torch.testing.assert_close(errors(weights,residual_gram(rows),train,held),reference,rtol=2e-7,atol=2e-7)


def test_amplitude_is_fit_by_paired_train_projection():
    import pytest
    from experiments.probe_frozen_native_graph_readout import fit_weights

    x = torch.tensor([[1.],[-1.],[1.],[-1.]],dtype=torch.float64)
    y = x * 2
    folds = [(torch.arange(2),torch.arange(2,4)),(torch.arange(2,4),torch.arange(2))]
    amplitude = trained_residual_scale(x,residual_gram(y),folds,1.)
    assert amplitude == pytest.approx(1.5)
    for fit,held in folds:
        prediction = fit_weights(x[fit],x[held],1.) @ y[fit]
        torch.testing.assert_close(prediction*amplitude,y[held])

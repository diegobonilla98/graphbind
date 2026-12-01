import pytest
import torch

from experiments.probe_nla_edge_scale import apply_scale, fit_scale


def test_fit_scale_uses_pooled_squared_error_and_disallows_sign_reversal():
    assert fit_scale([{'alignment':2.,'edge_energy':2.},
                      {'alignment':1.,'edge_energy':4.}]) == pytest.approx(.5)
    assert fit_scale([{'alignment':-1.,'edge_energy':2.}]) == 0.
    assert fit_scale([{'alignment':0.,'edge_energy':0.}]) == 0.


def test_same_scale_replays_materialized_correct_and_wrong_edges():
    y = torch.tensor([[1.,4.],[3.,0.]],dtype=torch.float64)
    inventory = torch.tensor([[2.,2.],[0.,1.]],dtype=torch.float64)
    residual = y-inventory
    updates = {'graph':torch.tensor([[.5,1.],[1.5,.5]],dtype=torch.float64),
               'foil':torch.tensor([[.25,.5],[1.,1.5]],dtype=torch.float64)}
    row = {'bag':float(residual.square().sum()),'edge_updates':{
        name:{'alignment':float((residual*delta).sum()),'edge_energy':float(delta.square().sum())}
        for name,delta in updates.items()}}
    for scale in (0.,.6,1.,1.5):
        output = apply_scale(row,scale)
        assert output['bag']==row['bag']
        for name,delta in updates.items():
            assert output[name]==pytest.approx(float((y-(inventory+scale*delta)).square().sum()))

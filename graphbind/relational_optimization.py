from pathlib import Path
import json
import time
import torch
from torch import Tensor
from .image_data import atomic_json
from .latent_graph_lm import GraphSampleError
from .relational_autoencoder import RelationalFeatureAutoencoder
from .relational_features import NativeFeatureRecord
from .relational_adapters import bank_parameters
from .schema import SceneGraph
from .graph_canonical import canonical_graph_json


def make_optimizer(model: RelationalFeatureAutoencoder, arm: str, purpose: str,
                   learning_rate: float, head_learning_rate: float | None = None) -> torch.optim.Optimizer:
    groups=[{'params':bank_parameters(model.base,f'{arm}_{purpose}'),'lr':learning_rate}]
    if purpose!='parser':groups.append({'params':list(model.readouts[f'{arm}_{purpose}'].parameters()),
                                       'lr':head_learning_rate or learning_rate})
    return torch.optim.AdamW(groups,lr=learning_rate,weight_decay=0.,fused=True)


def warmstart_update(model: RelationalFeatureAutoencoder, record: NativeFeatureRecord, graph: SceneGraph,
                     arm: str, purpose: str, optimizer: torch.optim.Optimizer) -> dict:
    target=record.values(arm).to(model.controller.device).clone()
    with model.adapter(f'{arm}_{purpose}'):
        optimizer.zero_grad(set_to_none=True)
        loss=(model.supervised_parser_loss(record,graph,arm) if purpose=='parser'
              else model.normalized_mse(model.reconstruct(graph,arm,purpose),target,arm))
        if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite {arm}/{purpose} warmstart loss')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters_for(arm,purpose),1.,error_if_nonfinite=True)
        optimizer.step()
    return {'loss':float(loss.detach()),'gradient_norm':float(norm)}


def valid_group_advantages(costs: Tensor, current: Tensor, reference: Tensor, kl_weight: float) -> Tensor:
    if len(costs)<2 or current.shape!=costs.shape or reference.shape!=costs.shape:
        raise ValueError('Conditional graph policy requires matched independent complete-trajectory samples')
    regularized=costs.detach()+kl_weight*(current-reference).detach()
    # Remove the common offset before summing so identical rewards give exactly zero advantage.
    centered=regularized-regularized[0]
    return centered-(centered.sum()-centered)/(len(costs)-1)


def graph_communication_cost(costs: Tensor, invalid: Tensor, failure_margin: float) -> Tensor:
    """Keep a failed transmission costlier than valid transmissions of the same image."""
    largest_valid = costs.masked_fill(invalid, -torch.inf).amax(dim=-1, keepdim=True)
    failed_cost = torch.maximum(costs, largest_valid) + failure_margin
    return torch.where(invalid, failed_cost, costs)


def joint_update(model: RelationalFeatureAutoencoder, record: NativeFeatureRecord, arm: str,
                 actor_optimizer: torch.optim.Optimizer, decoder_optimizer: torch.optim.Optimizer,
                 samples: int, kl_weight: float, temperature: float, token_budget: int,
                 failure_path: Path | None = None, sampler=None) -> dict:
    if samples<2:raise ValueError('Independent leave-one-out joint policy requires at least two full graphs')
    graphs=[];traces=[];started=time.monotonic();rejected=[]
    for attempt in range(2*samples):
        try:
            graph,trace=(sampler() if sampler else model.generate_graph(record,arm,True,temperature,token_budget))
            graphs.append(graph);traces.append(trace)
        except (GraphSampleError,ValueError,TypeError) as error:
            rejected.append({'attempt':attempt,'error':str(error),'raw_text':model.controller.last_generation.get('text')})
        if len(graphs)==samples:break
    if rejected and failure_path is not None:
        atomic_json(failure_path,{'rejected_proposals':rejected,'accepted_complete_graphs':[graph.model_dump() for graph in graphs],
            'arm':arm,'maximum_attempts':2*samples,'scope':'Explicit bounded rejection sampling of complete structurally valid graphs. No truncated/invalid graph enters reconstruction. Rejected proposals are retained, never relabeled as annotation negatives.'})
    if len(graphs)!=samples:
        raise GraphSampleError(f'Only {len(graphs)}/{samples} valid complete graphs within {2*samples} explicitly recorded attempts; no optimizer update')
    target=record.values(arm).to(model.controller.device).clone()
    with torch.no_grad():
        costs=torch.stack([model.normalized_mse(model.reconstruct(graph,arm),target,arm) for graph in graphs])
        reference=[model.policy_log_probs(record,arm,trace,reference=True).sum() for trace in traces]
        current=[model.policy_log_probs(record,arm,trace).sum() for trace in traces]
        ratios=torch.stack(current)-torch.stack(reference)
        advantages=valid_group_advantages(costs,torch.stack(current),torch.stack(reference),kl_weight)
    actor_optimizer.zero_grad(set_to_none=True);decoder_optimizer.zero_grad(set_to_none=True)
    with model.adapter(f'{arm}_parser'):
        for trace,advantage in zip(traces,advantages):
            log_probability=model.policy_log_probs(record,arm,trace).sum()
            (advantage.detach()*log_probability/samples).backward()
    actor_norm=torch.nn.utils.clip_grad_norm_(model.parameters_for(arm,'parser'),1.,error_if_nonfinite=True)
    recomputed=[]
    with model.adapter(f'{arm}_graph'):
        for graph in graphs:
            loss=model.normalized_mse(model.reconstruct(graph,arm),target,arm)
            recomputed.append(loss.detach())
            (loss/samples).backward()
    decoder_norm=torch.nn.utils.clip_grad_norm_(model.parameters_for(arm,'graph'),1.,error_if_nonfinite=True)
    recomputation=float((torch.stack(recomputed)-costs).abs().max())
    if recomputation>1e-5:raise ValueError('Parser rewards were not computed with the same pre-update reconstructor')
    actor_optimizer.step();decoder_optimizer.step()
    return {'normalized_mse':float(costs.mean()),'reference_sequence_log_ratio_nats':float(ratios.mean()),
        'reference_regularizer_scope':'Valid-trajectory conditional KL gradient. Unknown image-wise validity normalizers cancel under the zero-sum independent baseline; raw sequence log ratio is reported, not an exact conditional KL value.',
        'sampling_attempts':len(graphs)+len(rejected),'rejected_proposals':len(rejected),
        'distinct_canonical_graphs':len({canonical_graph_json(g) for g in graphs}),'sample_mse_std':float(costs.std(unbiased=False)),
        'actor_gradient_norm':float(actor_norm),'decoder_gradient_norm':float(decoder_norm),
        'reward_recomputation_max_abs':recomputation,'independent_complete_graphs':samples,
        'graph_label_supervision':False,'seconds':time.monotonic()-started,
        'mean_nodes':sum(len(g.nodes) for g in graphs)/samples,'mean_edges':sum(len(g.edges) for g in graphs)/samples,
        'graphs':[g.model_dump() for g in graphs]}

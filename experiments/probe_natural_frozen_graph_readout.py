"""Test whether a frozen whole-graph Qwen readout transfers to natural PSG."""
from dataclasses import replace
from hashlib import sha256
import json
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_natural_relational_readiness import DESTINATION as COHORT
from experiments.probe_frozen_native_graph_readout import whole_graph_vectors
from experiments.probe_psg_spatial_factors import ALPHAS, errors, residual_gram, weights
from experiments.run_psg_readiness_residual import prepare_training_view
from experiments.train_relational_residual import ARM, SETTINGS, load_examples, load_model, reviewed_reassignment
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_training import memory_guard

DESTINATION = OUTPUT/'natural_frozen_whole_graph_readout'


def direct_errors(coefficients: torch.Tensor, target_residuals: torch.Tensor,
                  fit: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
    """Measure MSE on reconstructed spatial feature tensors."""
    prediction = coefficients.float() @ target_residuals[fit]
    return (prediction-target_residuals[held]).square().mean(1)



@torch.no_grad()
def run(destination=DESTINATION) -> dict:
    destination.mkdir(parents=True, exist_ok=False)
    settings = json.loads(SETTINGS.read_text())
    memory_guard(dict(settings, output_dir=str(destination)))
    torch.set_num_threads(8)
    started = time.monotonic()
    data = json.loads((COHORT/'manifest.json').read_text())
    quality = json.loads((OUTPUT/'psg_role_quality.json').read_text())
    review = json.loads((OUTPUT/'reviewed_natural_roles'/'decisions.json').read_text())['reviews']['psg']
    train = load_examples(prepare_training_view(data['train'],quality['cohorts']['pilot_training']['flagged_edges']))
    dev = load_examples(data['development'])
    reviewed = [(i, replace(e, graph=reviewed_reassignment(e.graph, review[e.row['id']])))
                for i,e in enumerate(dev) if review.get(e.row['id'], {}).get('decision')=='accepted']
    checkpoint = SOURCE/'supervised_initialization.pt'
    model = load_model(settings, checkpoint).eval()
    model.readouts['spatial_graph'].queries.copy_(model.readouts['spatial_bag'].queries)
    examples = train+dev
    atomic_json(destination/'protocol.json',{
        'checkpoint':str(checkpoint), 'target':'Unchanged native spatial activations',
        'train_ids':[e.row['id'] for e in train], 'development_ids':[e.row['id'] for e in dev],
        'reviewed_swaps':[e.row['id'] for _,e in reviewed], 'alphas':ALPHAS,
        'scope':'Frozen pretrained bag decoder supplies baseline. Fit a residual with whole-graph or bag language states. '
                'Both use the same frozen adapter and query vectors. Select ridge penalty with TRAIN-family folds.',
    })
    center = model.spatial_mean.cpu()
    scale = model.spatial_variance.cpu().sqrt()
    residuals = torch.empty((len(examples),center.numel()))
    basal = {}
    denominator = []
    for i,e in enumerate(examples):
        if e.bag not in basal:
            basal[e.bag] = model.reconstruct(e.graph,ARM,'bag').float().cpu()
        h = feature_for(e.row,SOURCE,model.contract).values(ARM).float()
        residuals[i] = ((h-basal[e.bag])/scale).flatten()
        denominator.append((((h-center)/scale).square()).mean().item())
        if (i+1)%64==0:
            atomic_json(destination/'state.json',{'stage':'frozen_bag_targets','examples':i+1})
    target = residual_gram(residuals)
    del basal
    folds = torch.tensor([int.from_bytes(sha256(e.row['source_group'].encode()).digest()[:4],'big')%4 for e in train])
    fold_pairs = [((folds!=i).nonzero().flatten(),(folds==i).nonzero().flatten()) for i in range(4)]
    fit = torch.arange(len(train))
    held = torch.arange(len(train),len(examples))
    query = examples+[e for _,e in reviewed]
    false_query = torch.arange(len(examples),len(query))
    true_query = held[[i for i,_ in reviewed]]
    by_scope = {}
    for scope in ('graph','bag'):
        with model.adapter(f'{ARM}_bag'):
            vectors = whole_graph_vectors(model,query,scope)
        stacked = torch.stack([vectors[canonical_graph_json(e.graph,include_edges=scope=='graph')] for e in query])
        gram = (stacked @ stacked.T).double()
        cv = {alpha:sum(errors(weights(gram,tr,te,alpha),target,tr,te).sum().item()
                        for tr,te in fold_pairs) for alpha in ALPHAS}
        best = min(cv,key=cv.get)
        nominal_weights = weights(gram,fit,held,best)
        swapped_weights = weights(gram,fit,false_query,best)
        predicted = direct_errors(nominal_weights,residuals,fit,held)
        swapped = direct_errors(swapped_weights,residuals,fit,true_query)
        max_reconstruction_discrepancy = max(
            (predicted-errors(nominal_weights,target,fit,held)).abs().max().item(),
            (swapped-errors(swapped_weights,target,fit,true_query)).abs().max().item(),
        )
        numerical_check = {'scope':scope,'maximum_absolute_mse_difference':max_reconstruction_discrepancy,
                           'tolerance':1e-5,'gram_accumulation':'float64', 'primary_measurement':'direct feature MSE'}
        atomic_json(destination/f'{scope}_numerical_check.json',numerical_check)
        if max_reconstruction_discrepancy > numerical_check['tolerance']:
            raise ValueError(f'{scope} direct/Gram discrepancy {max_reconstruction_discrepancy:.8g} exceeds tolerance')
        by_scope[scope] = dict(alpha=best,train_family_cv=cv,errors=predicted.tolist(),
                              max_gram_vs_direct_mse_difference=max_reconstruction_discrepancy,
                              reviewed_reassignments=[dict(id=e.row['id'],actual_error=predicted[i].item(),
                                  wrong_error=wrong.item(),ranked_correctly=bool(predicted[i]<wrong))
                                  for (i,e),wrong in zip(reviewed,swapped)])
        atomic_json(destination/'state.json',{'stage':'ridge_fit','finished_scope':scope})
    records = [dict(id=e.row['id'],family=e.row['source_group'],baseline=b,gain=bag-full,
                    graph_error=full,bag_error=bag,frozen_bag_error=frozen)
               for e,b,bag,full,frozen in zip(dev,denominator[len(train):],by_scope['bag']['errors'],
                                             by_scope['graph']['errors'],target.diag()[held].tolist())]
    den = sum(r['baseline'] for r in records)
    fve = {scope+'_fve':1-sum(r[scope+'_error'] for r in records)/den for scope in ('graph','bag','frozen_bag')}
    gain = family_interval(records,'gain','baseline',SEED,10000)
    result = dict(status='completed',train_records=len(train),development_records=len(dev),seconds=time.monotonic()-started,
                  **fve,graph_minus_bag=gain,readouts=by_scope,records=records,
                  reconstruction_gate=gain['ci95'][0]>0 and fve['graph_fve']>fve['frozen_bag_fve'])
    atomic_json(destination/'result.json',result)
    atomic_json(destination/'state.json',{'stage':'completed'})
    return result


if __name__ == '__main__':
    print(json.dumps({k:v for k,v in run().items() if k not in ('readouts','records')},indent=2))

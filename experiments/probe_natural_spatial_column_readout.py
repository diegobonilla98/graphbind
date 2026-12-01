"""Evaluate a reflection-consistent graph-only spatial readout with shared column weights."""
from collections import defaultdict
from hashlib import sha256
import json
from math import exp, fsum, isqrt
import time

import torch

from experiments.calibrate_relational_target import SEED, SOURCE
from experiments.prepare_natural_direction_pairs import DESTINATION as PAIRS, make_manifest
from experiments.probe_frozen_native_graph_readout import fit_weights
from experiments.probe_natural_direction_pairs import contextual_order, graph_vectors
from experiments.probe_psg_spatial_factors import ALPHAS, errors, features, graph_kernel, residual_gram, weights
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

DESTINATION = PAIRS/'spatial_column_readout'
WIDTH_SCALE = .35


def column_features(graph: SceneGraph, width: int, ranker=contextual_order) -> list[dict]:
    """Place graph-described labels near a native column using symbolic context only."""
    ranks = ranker(graph)
    nodes = [n for n in graph.nodes if n.id in ranks]
    columns = []
    for col in range(width):
        x = (2*col+1-width)/width
        accumulated = defaultdict(list)
        for node in nodes:
            p = ranks[node.id]
            activation = exp(-.5*((x-p)/WIDTH_SCALE)**2)-exp(-.5*((x+p)/WIDTH_SCALE)**2)
            accumulated[('label',node.label)].append(activation)
            for attribute in set(node.attributes):
                accumulated[('attribute',node.label,attribute)].append(activation)
        scale = max(1.,len(graph.nodes)**.5)
        columns.append({key:fsum(values)/scale for key,values in accumulated.items()})
    return columns


def partitions(train: list[dict], width: int) -> list[tuple[torch.Tensor,torch.Tensor]]:
    by_family = torch.tensor([int.from_bytes(sha256(p['family'].encode()).digest()[:4],'big')%4 for p in train])
    folds = by_family.repeat_interleave(width)
    return [((folds!=i).nonzero().flatten(),(folds==i).nonzero().flatten()) for i in range(4)]


def select_alpha(kernel, targets, folds, solver):
    return {alpha:sum(errors(solver(kernel,fit,held,alpha),targets,fit,held).sum().item()
                      for fit,held in folds) for alpha in ALPHAS}


def trained_residual_scale(x: torch.Tensor, kernel: torch.Tensor, folds, alpha: float) -> float:
    """Fit one nonnegative amplitude from out-of-fold TRAIN predictions."""
    correlation, energy = 0., 0.
    for fit,held in folds:
        coefficients = fit_weights(x[fit],x[held],alpha)
        correlation += float((coefficients*kernel[held][:,fit]).sum())
        energy += float(((coefficients@kernel[fit][:,fit])*coefficients).sum())
    return max(0.,correlation/max(energy,1e-12))


@torch.no_grad()
def run(destination=DESTINATION, manifest=None, ranker=contextual_order, calibrate: bool = False) -> dict:
    started = time.monotonic()
    destination.mkdir(exist_ok=False)
    manifest = make_manifest() if manifest is None else manifest
    train, dev = (manifest['splits'][s] for s in ('train','development'))
    contract = NativeFeatureContract()
    width = isqrt(contract.tokens)
    if width*width != contract.tokens:
        raise ValueError('Spatial probe requires a square native cached visual grid')
    levels, channels = len(contract.levels),contract.channels
    stats = torch.load(SOURCE/'supervised_initialization.pt',weights_only=True,
                       map_location='cpu',mmap=True)['learned']
    mean = stats['spatial_mean']
    scale = stats['spatial_variance'].sqrt()
    shapes = (levels,width,width,channels)
    summary = {'width':width,'feature_contract':contract.fingerprint(),'localization_bandwidth':WIDTH_SCALE,
               'training_families':[r['family'] for r in train],'development_families':[r['family'] for r in dev],
               'graph_position_rule':ranker.__name__, 'train_only_amplitude_calibration':calibrate,
               'scope':'Train-only ridge shared across columns with a graph-only signed spatial residual. '
                       'Same native spatial target and input graph representation.'}
    atomic_json(destination/'protocol.json',summary)

    def target(row,cache):
        record = feature_for(row,cache,contract)
        merged_grid = record.latents.tensors['image_grid_thw'][0].tolist()
        merge = record.latents.spatial_merge_size
        if merged_grid != [1,width*merge,width*merge]:
            raise ValueError('Source target does not use the expected native grid')
        return ((record.values('spatial').float()-mean)/scale).reshape(shapes)

    descriptors, train_columns, dev_columns = [], [], []
    paired_mean = torch.empty((len(train),mean.numel()))
    paired_delta = torch.empty((len(train)*width,levels*width*channels))
    for i,pair in enumerate(train+dev):
        original,mirrored = pair['original'],pair['mirrored']
        g,m = (SceneGraph.model_validate(r['graph']) for r in (original,mirrored))
        bag = features(g,False)
        if bag != features(m,False):
            raise ValueError('Pair reflection changed the inventory representation')
        descriptors.append(bag)
        if i < len(train):
            train_columns.extend(column_features(g,width,ranker))
            a,b = target(original,SOURCE),target(mirrored,PAIRS)
            paired_mean[i] = ((a+b)*.5).flatten()
            paired_delta[i*width:(i+1)*width] = ((a-b)*.5).permute(2,0,1,3).reshape(width,-1)
        else:
            dev_columns.extend(column_features(g,width,ranker)+column_features(m,width,ranker))
    x,z = graph_vectors(train_columns,dev_columns)
    column_target_kernel = residual_gram(paired_delta)
    folds = partitions(train,width)
    cv = select_alpha(x,column_target_kernel,folds,lambda x,tr,te,alpha:fit_weights(x[tr],x[te],alpha))
    alpha = min(cv,key=cv.get)
    amplitude = trained_residual_scale(x,column_target_kernel,folds,alpha) if calibrate else 1.
    shift = (fit_weights(x,z,alpha).float()@paired_delta).reshape(len(dev),2,width,levels,width,channels)
    shift.mul_(amplitude)
    shift = shift.permute(0,1,3,4,2,5).contiguous()
    if not torch.allclose(shift[:,0],-shift[:,1],rtol=1e-5,atol=1e-7):
        raise ValueError('Predicted graph residual differs under sign reversal')

    bag_kernel = graph_kernel(descriptors[:len(train)],descriptors[len(train):])
    bag_targets = residual_gram(paired_mean)
    bag_cv = select_alpha(bag_kernel,bag_targets,partitions(train,1),weights)
    bag_alpha = min(bag_cv,key=bag_cv.get)
    tr = torch.arange(len(train))
    dv = torch.arange(len(train),len(train)+len(dev))
    bag_prediction = (weights(bag_kernel,tr,dv,bag_alpha).float()@paired_mean).reshape(len(dev),*shapes)
    records = []
    for i,pair in enumerate(dev):
        for j,(name,cache) in enumerate((('original',SOURCE),('mirrored',PAIRS))):
            h = target(pair[name],cache)
            baseline = (bag_prediction[i]-h).square().mean().item()
            corrected = (bag_prediction[i]+shift[i,j]-h).square().mean().item()
            wrong = (bag_prediction[i]+shift[i,1-j]-h).square().mean().item()
            records.append(dict(id=pair[name]['id'],family=pair['family'],baseline=h.square().mean().item(),
                                graph_error=corrected,bag_error=baseline,gain=baseline-corrected,total=1,
                                correct=float(corrected<wrong)+.5*float(corrected==wrong),role_margin=wrong-corrected))
    denominator = sum(r['baseline'] for r in records)
    result = summary | {
        'graph_fve':1-sum(r['graph_error'] for r in records)/denominator,
        'bag_fve':1-sum(r['bag_error'] for r in records)/denominator,
        'graph_minus_bag':family_interval(records,'gain','baseline',SEED,10000),
        'direction_accuracy':family_interval(records,'correct','total',SEED,10000),
        'direction_margin':family_interval(records,'role_margin','baseline',SEED,10000),
        'graph_alpha':alpha,'graph_training_cv':cv,'graph_residual_amplitude':amplitude,'bag_alpha':bag_alpha,'bag_training_cv':bag_cv,
        'records':records,'seconds':time.monotonic()-started,
    }
    atomic_json(destination/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','training_families','development_families')},indent=2))

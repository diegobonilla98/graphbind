"""Fit an internal visual-token adapter using paired frozen TRAIN activations."""
import argparse
from pathlib import Path

import torch

from experiments.study_graph_representations import design
from graphbind.image_data import atomic_json, image_sha256


def run(paired, out):
    torch.set_num_threads(6)
    d=torch.load(paired,map_location='cpu',weights_only=True,mmap=True)
    y=d['views']['spatial'].float()
    # Compress only the generator's internal predicted token field to a 6x6 grid.
    x=d['views']['30'][:,-1].float()
    low=y.reshape(-1,6,2,6,2,y.shape[-1]).mean((2,4)).flatten(1)
    n=d['n_train']
    labels=torch.arange(n)
    scores={}
    for penalty in (.03,.3,3.,30.):
        error=base=0.
        for f in range(4):
            train,dev=labels[labels%4!=f],labels[labels%4==f]
            mu=low[train].mean(0)
            pred=design(x,train,dev,penalty)@(low[train]-mu)
            error+=float((low[dev]-mu-pred).square().sum())
            base+=float((low[dev]-mu).square().sum())
        scores[penalty]=1-error/base
    penalty=max(scores,key=scores.get)
    x_mean=x[:n].mean(0)
    support=x[:n]-x_mean
    gram=support@support.T
    gram.diagonal().add_(penalty*gram.diagonal().mean())
    coarse_mean=low[:n].mean(0)
    dual=torch.linalg.solve(gram,low[:n]-coarse_mean)
    native_mean=y[:n].mean(0)
    projection=((x[n:]-x_mean)@support.T@dual).reshape(-1,6,6,y.shape[-1])
    correction=projection.repeat_interleave(2,dim=1).repeat_interleave(2,dim=2).reshape_as(y[n:])
    norm=(y[n:]-native_mean).square().sum()
    fve=1-(y[n:]-native_mean-correction).square().sum()/norm
    out.mkdir(exist_ok=False,parents=True)
    torch.save({'input_mean':x_mean,'support':support,'dual':dual,'native_mean':native_mean,
                'grid':6,'native_side':12,'layer':30,'slots':1},out/'bridge.pt')
    atomic_json(out/'summary.json',{'train':n,'held':len(y)-n,'train_only_cv_coarse_fve':scores,
                'ridge':penalty,'held_raw_spatial_fve':float(fve),'source_sha256':image_sha256(paired),
                'meaning':'Predicts a synthetic visual-token field from one contextual vector. Online generator consumes no source patches.'})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paired',type=Path);p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))

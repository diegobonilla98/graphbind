from pathlib import Path
import hashlib
import json
import time
import torch
from torch import Tensor
from .graph_canonical import canonical_graph_json
from .image_data import atomic_json
from .relational_autoencoder import RelationalFeatureAutoencoder
from .relational_evaluation import family_interval, feature_for
from .relational_features import NativeFeatureContract
from .relational_optimization import make_optimizer, warmstart_update
from .schema import SceneGraph


def diagnostic_descriptor(values: Tensor, projection: Tensor, positions: Tensor) -> Tensor:
    reduced=values.float()@projection
    if values.shape[1]==1:reduced=reduced.expand(-1,positions.shape[0],-1)
    return torch.einsum('lnc,np->lpc',reduced,positions).flatten()


def feature_information_diagnostic(controlled: dict, output: Path, contract: NativeFeatureContract,
                                    seed: int) -> dict:
    generator=torch.Generator().manual_seed(seed)
    projection=torch.randn(contract.channels,64,generator=generator)/contract.channels**.5
    positions=torch.randn(contract.tokens,4,generator=generator)
    positions[:,0]=1
    positions[:,1:]-=positions[:,1:].mean(0,keepdim=True)
    positions/=positions.norm(dim=0,keepdim=True)
    result={};models={}
    for arm in ['pooled','spatial']:
        features={name:torch.stack([diagnostic_descriptor(feature_for(row,output,contract).values(arm),projection,positions)
                    for row in rows]) for name,rows in controlled.items() if name!='test'}
        scores=[];models[arm]={}
        for kind in ['spatial','attribute_binding','individual_binding']:
            train_indices=[i for i,r in enumerate(controlled['train']) if r['kind']==kind]
            dev_indices=[i for i,r in enumerate(controlled['dev']) if r['kind']==kind]
            x=features['train'][train_indices].double();y=torch.tensor([controlled['train'][i]['variant'] for i in train_indices],dtype=torch.float64)
            mean=x.mean(0);scale=x.std(0,unbiased=False).clamp_min(.02);x=(x-mean)/scale
            folds=torch.tensor([int(hashlib.sha256(controlled['train'][i]['source_group'].encode()).hexdigest()[:8],16)%3 for i in train_indices])
            candidates=[]
            for ridge in [.01,.1,1.,10.]:
                errors=[]
                for fold in range(3):
                    fit=folds!=fold;held=~fit
                    gram=x[fit]@x[fit].T;gram.diagonal().add_(ridge*int(fit.sum()))
                    weights=x[fit].T@torch.linalg.solve(gram,y[fit]-.5)
                    errors.append(float((x[held]@weights+.5-y[held]).square().mean()))
                candidates.append({'ridge':ridge,'training_family_cv_mse':sum(errors)/3})
            ridge=min(candidates,key=lambda v:v['training_family_cv_mse'])['ridge']
            gram=x@x.T;gram.diagonal().add_(ridge*len(x));weights=x.T@torch.linalg.solve(gram,y-.5)
            held=(features['dev'][dev_indices].double()-mean)/scale
            predicted=(held@weights+.5)>=.5
            for j,index in enumerate(dev_indices):
                row=controlled['dev'][index]
                scores.append({'id':row['id'],'family':row['source_group'],'kind':kind,
                    'correct':int(predicted[j]==bool(row['variant'])),'total':1})
            models[arm][kind]={'mean':mean.float(),'scale':scale.float(),'weights':weights.float(),'ridge':ridge,'cv':candidates}
        result[arm]={'accuracy':family_interval(scores,'correct','total',seed),
            'per_kind':{kind:family_interval([r for r in scores if r['kind']==kind],'correct','total',seed)
                for kind in ['spatial','attribute_binding','individual_binding']},
            'paired_wrong_variant_accuracy':1-sum(r['correct'] for r in scores)/len(scores),'records':scores}
    torch.save({'projection':projection,'positions':positions,'models':models,'contract_checksum':contract.fingerprint()},output/'feature_probe.pt')
    report={'arms':result,'descriptor_dim':len(contract.levels)*4*64,'chance':.5,
        'scope':'Matched fixed random projections and ridge readouts, TRAIN-family CV, controlled development families only. No controlled final-test examples used. Not autoencoder accuracy or a natural-image benchmark.'}
    atomic_json(output/'feature_information_diagnostic.json',report)
    return report


def workload_benchmark(model: RelationalFeatureAutoencoder, rows: list[dict], families: list[str],
                       output: Path, settings: dict) -> dict:
    initial=model.learned_state();tokenizer=model.controller.processor.tokenizer
    lengths={row['id']:len(tokenizer.encode(canonical_graph_json(SceneGraph.model_validate(row['graph'])),add_special_tokens=False)) for row in rows}
    ordered=sorted(rows,key=lambda row:lengths[row['id']])
    indices=sorted({0,len(rows)//4,len(rows)//2,3*len(rows)//4,len(rows)-1})
    probes=[ordered[i] for i in indices];timings=[]
    for arm in ['pooled','spatial']:
        for purpose in ['graph','bag','parser']:
            optimizer=make_optimizer(model,arm,purpose,settings['learning_rate'],settings['head_learning_rate'])
            for row in probes:
                record=feature_for(row,output,model.contract)
                target=record.values(arm).to(model.controller.device).clone()
                model.set_statistics(arm,torch.zeros_like(target),target.square().mean((1,2),keepdim=True).clamp_min(.01))
                started=time.monotonic()
                metric=warmstart_update(model,record,SceneGraph.model_validate(row['graph']),arm,purpose,optimizer)
                torch.cuda.synchronize()
                timings.append({'arm':arm,'purpose':purpose,'graph_tokens':lengths[row['id']],
                    'id':row['id'],'seconds':time.monotonic()-started,**metric})
                print(json.dumps({'benchmark':timings[-1]}),flush=True)
    model.load_learned_state(initial)
    estimates={}
    for count in settings['train_family_candidates']:
        included=set(families[:count]);selected=[r for r in rows if r['source_group'] in included]
        total=0.
        for row in selected:
            for arm in ['pooled','spatial']:
                for purpose in ['graph','bag','parser']:
                    options=[r for r in timings if r['arm']==arm and r['purpose']==purpose]
                    nearest=min(options,key=lambda value:abs(value['graph_tokens']-lengths[row['id']]))
                    total+=nearest['seconds']
        estimates[str(count)]={'records':len(selected),'predicted_optimizer_seconds':total,
            'predicted_with_25_percent_headroom':1.25*total+1200}
    fits=[n for n in settings['train_family_candidates'] if estimates[str(n)]['predicted_with_25_percent_headroom']<=settings['budget_seconds']['warmstart']]
    result={'measurements':timings,'estimates':estimates,'selected_families':max(fits) if fits else None,
        'gradient_checkpointing':model.checkpointing,
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'scope':'Complete native forward/backward/optimizer measurements at graph-length quantiles including largest graph, both arms and all six independent warmstart components. Benchmark parameter changes are discarded; this is a throughput estimate, not a learned checkpoint.'}
    atomic_json(output/'workload_benchmark.json',result)
    return result

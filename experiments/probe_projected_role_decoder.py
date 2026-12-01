"""Test low-energy natural holder corrections using gradients on disjoint TRAIN cases."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_scoped_role_readout import padded_box, scoped_graph
from experiments.probe_graph_reconstruction_intervention import (
    NATURAL, PRIOR_VCOCO, SHAPE, log_odds, multiply, natural_coefficients, natural_rows, prompts,
)
from experiments.probe_natural_role_support_refit import nominations, render_review, reviewed
from experiments.probe_psg_holding_support_dose import DESTINATION as PSV
from experiments.probe_vcoco_actor_readout import xyxy
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM, registered_coco_pixels
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import Edge, Node, SceneGraph

OUT = OUTPUT/'projected_role_decoder'
HELD_ITEMS = {'frisbee':3,'tennis racket':3,'cell phone':2,'umbrella':2,'remote':2}
AMPLITUDES = (0,2,4,8,16,32,64)
MAX_CALIBRATION_FVE_COST = .005


def prepare():
    OUT.mkdir(exist_ok=False)
    used_vcoco = json.loads((NATURAL/'review_manifest.json').read_text())['cases']
    used_crossed = json.loads((OUTPUT/'natural_crossed_roles'/'hard_geometry'/'protocol.json').read_text())['review']
    excluded = {r['family'] for r in used_vcoco}|{r['row']['source_group'] for r in used_crossed}
    rows = [r for r in nominations(tuple(HELD_ITEMS),HELD_ITEMS,excluded) if r['split']=='fresh']
    atomic_json(OUT/'held_precommit.json',{'cases':rows,'source_sha256':image_sha256(Path(__file__)),
        'scope':'Select by smallest absolute geometry gap per item from public confirmed V-COCO hold annotations. '
                'No project held or prior fit family is admitted. Categories were chosen to differ from bat and cup.'})
    def read(r):
        return r|{'path':str(registered_coco_pixels(r['raw_path'],r['hash'],OUT/'pixels'))}
    with ThreadPoolExecutor(max_workers=6) as pool:
        cases = list(pool.map(read,rows))
    cases.sort(key=lambda r:(r['item_label'],r['image_id']))
    render_review(cases,OUT)
    atomic_json(OUT/'review_manifest.json',{'precommit_sha256':image_sha256(OUT/'held_precommit.json'),'cases':cases})
    return cases


def graph_case(row,foil,item,boxes,panel,source):
    scaled = [[round(v*1000) for v in b] for b in boxes[:2]]
    question = f'Which of these two people is visibly gripping the {item}? Coordinates are normalized to 0–1000.'
    text = prompts(question,f'person in {scaled[0]}',f'person in {scaled[1]}')
    return {'row':row,'foil':foil,'item':item,'panel':panel,'questions':text,'source':source}


def from_visual(row,size,annotations):
    return [padded_box(xyxy(annotations[k]['bbox'],size),size) for k in ('holder','foil','item')]


def panels():
    metadata = json.loads((PSV/'review_manifest.json').read_text())['cases']
    decisions = json.loads((PSV/'visual_decisions.json').read_text())
    if decisions['review_manifest_sha256'] != image_sha256(PSV/'review_manifest.json'):
        raise ValueError('Donor visual approvals differ from the reviewed photos')
    train = [graph_case(r['row'],SceneGraph.model_validate(r['foil']),r['item_label'],
                from_visual(r['row'],r['size'],r['box_annotations']),'basis',SOURCE)
             for r in metadata if decisions['decisions'][r['image_id']]['accepted']]
    groups, info = reviewed()
    calibration = [graph_case(row,foil,row['held_item'],
                    from_visual(row,info[row['id']]['size'],info[row['id']]['box_annotations']),'calibration',NATURAL)
                   for row,foil in groups['fitting_candidate']]
    fit, known = natural_rows()
    old = [graph_case(r,f,item,box,'old_'+label,NATURAL) for label,r,f,item,box in known]
    manifest = OUT/'review_manifest.json'
    review = json.loads((OUT/'visual_decisions.json').read_text())
    if review['manifest_sha256']!=image_sha256(manifest):
        raise ValueError('Held approvals no longer match the photographed nominations')
    fresh = []
    source = json.loads(manifest.read_text())['cases']
    if set(review['cases']) != {str(r['image_id']) for r in source}:
        raise ValueError('Every nominated image must have a review decision')
    for r in source:
        accepted = review['cases'][str(r['image_id'])]
        if not accepted['accepted']:
            continue
        boxes = [xyxy(r['box_annotations'][k]['bbox'],r['size']) for k in ('holder','foil','item')]
        nodes = [Node(id=f'p{i}',label='person',box=b,attributes=a) for i,(b,a)
                 in enumerate(zip(boxes[:2],accepted['attributes'],strict=True))]
        nodes.append(Node(id='object',label=r['item_label'],box=boxes[2]))
        graphs = [scoped_graph(SceneGraph(nodes=nodes,edges=[Edge(source=f'p{i}',target='object',predicate='holding')]),
                               r['size']) for i in (0,1)]
        if canonical_graph_json(graphs[0])==canonical_graph_json(graphs[1]) or image_sha256(Path(r['path']))!=r['hash']:
            raise ValueError('Held graph edit collapsed or the bytes no longer match')
        row={'id':f'vcoco:{r["image_id"]}','source_group':r['family'],'graph':graphs[0].model_dump(),
             'registered_pixels':r['path'],'provenance':{'image_sha256':r['hash'],'dataset':'vcoco'}}
        ex=graph_case(row,graphs[1],r['item_label'],[padded_box(b,r['size']) for b in boxes],'new_categories',OUT)
        fresh.append(ex | {'geometry_gap':r['gap']})
    cases = train+calibration+old+fresh
    for get in (lambda r:r['source_group'],lambda r:r['provenance']['image_sha256']):
        all_ids = [get(r) for r in fit+[c['row'] for c in cases]]
        if len(set(all_ids))!=len(all_ids):
            raise ValueError('The decoder fit, basis, calibration and held panels must be disjoint')
    if len(train)!=15 or len(calibration)!=6 or len(old)!=10 or len(fresh)<5:
        raise ValueError('Insufficient precommitted independent role cases')
    return fit,cases


def behavior_gradient(controller,native,questions,midpoint,scale):
    """Return derivatives with respect to one level-normalized feature tensor."""
    token_ids = [controller.processor.tokenizer.encode(x,add_special_tokens=False) for x in ('A','B')]
    if any(len(c)!=1 for c in token_ids) or token_ids[0]==token_ids[1]:
        raise ValueError('Actor answers must be two different native tokens')
    ids = [x[0] for x in token_ids]
    grads, margins = [], []
    center = midpoint.to(controller.device)
    level_scale = scale.to(controller.device)
    for i,prompt in enumerate(questions):
        with torch.enable_grad():
            unit = torch.zeros(SHAPE,device=controller.device,dtype=torch.float32,requires_grad=True)
            z = (center+unit*level_scale).to(native.levels.dtype)
            original = controller.retask(native.latents,prompt)
            state = replace(original,pooled=z[0],deepstack=list(z[1:]))
            feed = {k:v.to(controller.device) for k,v in state.tensors.items()}
            with controller.cached_vision(state):
                hidden = controller.model.model(**feed,pixel_values=torch.zeros(1,device=controller.device),
                    use_cache=False,return_dict=True).last_hidden_state[0,-1]
                answer = controller.model.lm_head(hidden)[ids].float()
            margin = (answer[0]-answer[1])*(1 if i==0 else -1)
            gradient, = torch.autograd.grad(margin,unit)
        if controller.last_vision_cache_calls!=1 or not torch.isfinite(gradient).all():
            raise ValueError('Behavioral derivative failed the frozen native input contract')
        grads.append(gradient.detach().cpu())
        margins.append(float(margin.detach()))
    result = sum(grads)/len(grads)
    if result.norm().item() <= 1e-8:
        raise ValueError('No actor response derivative at the graph midpoint')
    return result,margins


def descriptors_for(case):
    from experiments.probe_role_factor_support import shared_factors
    from experiments.probe_scoped_role_readout import descriptors
    first,second = (descriptors(g,'interaction') | shared_factors(g,True)
                    for g in (SceneGraph.model_validate(case['row']['graph']),case['foil']))
    return {k:first.get(k,0.)-second.get(k,0.) for k in first.keys()|second.keys()
            if first.get(k,0.) != second.get(k,0.)}


class Corrections:
    def __init__(self,train,gradients,decoder_directions):
        self.gradients = F.normalize(gradients.flatten(1),dim=1)
        cov = (self.gradients@self.gradients.T).double()
        self.project = torch.linalg.pinv(cov, hermitian=True, rtol=1e-6).float()
        descriptors = [descriptors_for(c) for c in train]
        self.keys = sorted({k for d in descriptors for k in d},key=repr)
        self.fitted_graphs = self.vector(descriptors)
        gram = self.fitted_graphs@self.fitted_graphs.T
        reg = .3*gram.diag().mean().clamp_min(1e-9)
        self.reg_inverse = torch.linalg.inv(gram+reg*torch.eye(len(gram),dtype=gram.dtype)).float()
        self.median = decoder_directions.flatten(1).norm(dim=1).median().item()

    def vector(self,rows):
        return torch.tensor([[d.get(k,0.) for k in self.keys] for d in rows],dtype=torch.float32)

    def predict(self,case,delta,swapped=False):
        features = self.vector([descriptors_for(case)])[0]
        if swapped:
            delta,features = -delta,-features
        q = (delta.flatten()@self.gradients.T)@self.project@self.gradients
        a = (features@self.fitted_graphs.T)@self.reg_inverse@self.gradients
        return {'projected':q.reshape(SHAPE),'learned':(self.median*a).reshape(SHAPE)}


def prediction(midpoint,direction,scale):
    return midpoint + scale*direction/2, midpoint-scale*direction/2


def mse(pred,target,scale):
    return float((((pred-target)/scale).square()).mean())


def scores_for_fields(controller,native,case,mid,d0,adjustments,expected,normalizer,base):
    fields = {'base.correct':expected[0],'base.swapped':expected[1]}
    for name,update in adjustments.items():
        true,wrong = prediction(mid,d0+update,normalizer)
        fields.update({f'{name}.correct':true,f'{name}.swapped':wrong})
    logit = log_odds(controller,native,case['questions'],fields)
    return {arm:{'true':logit[f'{arm}.correct']['mean'],'wrong':logit[f'{arm}.swapped']['mean'],
                 'native_cost':mse(fields[f'{arm}.correct'],native.levels.float(),normalizer),
                 'original_cost':mse(fields['base.correct'],native.levels.float(),normalizer),
                 'norm_delta_from_base':float(update.norm()) if update is not None else 0.}
            for arm,update in ({'base':None}|adjustments).items()} | {'baseline':base}


def get_paired(records,name):
    scores = [r['arms'][name] for r in records]
    pair = torch.tensor([[s['true'],s['wrong']] for s in scores],dtype=torch.float64)
    objective = (F.softplus(-pair[:,0])+F.softplus(pair[:,1])).mean().item()/2.
    base = sum(r['arms']['baseline'] for r in records)
    fve_gain = sum(s['original_cost']-s['native_cost'] for s in scores)/base
    return objective,fve_gain


def summary(records):
    metrics = {}
    for arm in records[0]['arms']:
        if arm=='baseline':
            continue
        data = []
        for r in records:
            a = r['arms'][arm]
            b = r['arms']['baseline']
            data.append({'family':r['family'],'one':1,'correct':a['true']>0,'flip':a['true']>0>a['wrong'],
                         'logit_delta':a['true']-a['wrong'],'baseline':b,'gain':b-a['native_cost'],
                         'change':a['original_cost']-a['native_cost']})
        metrics[arm]={'n':len(data),'answers':sum(r['correct'] for r in data),'flips':sum(r['flip'] for r in data),
                      'fve':family_interval(data,'gain','baseline',SEED,4000),
                      'fve_vs_base':family_interval(data,'change','baseline',SEED,4000),
                      'logit_delta':family_interval(data,'logit_delta','one',SEED,4000)}
    return metrics


def native_case(controller,case,spec):
    row = case['row']
    source = case['source']
    if source!=OUT or (OUT/'native_features'/f'{row["provenance"]["image_sha256"]}.pt').exists():
        return feature_for(row,source,spec)
    native = extract_native_features(controller,Path(row['registered_pixels']),spec)
    if native.image_sha256!=row['provenance']['image_sha256']:
        raise ValueError('The restored and evaluated source photos differ')
    native.save(OUT/'native_features'/f'{native.image_sha256}.pt')
    return native


def choose_scales(calibration):
    selected, curves = {}, {}
    for method in ('projected','learned'):
        values = []
        for t in AMPLITUDES:
            loss,gain = get_paired(calibration,f'{method}_{t}' if t else 'base')
            values.append({'amplitude':t,'pair_logistic_loss':loss,'fve_gain_vs_base':gain})
        curves[method] = values
        feasible = [row for row in values if row['fve_gain_vs_base']>=-MAX_CALIBRATION_FVE_COST]
        selected[method] = min(feasible,key=lambda r:(r['pair_logistic_loss'],r['amplitude']))['amplitude']
    return selected,curves


def validate_controls(correction,d0,case):
    # Use one graph-instance-independent seed, so swapping the input edge also swaps the placebo sign.
    key = int.from_bytes(sha256(case['row']['source_group'].encode()).digest()[:6],'big')
    sign = (torch.randint(0,2,SHAPE,generator=torch.Generator().manual_seed(SEED+key))*2-1)
    sham = correction*sign
    if not torch.equal(sham.abs(),correction.abs()):
        raise ValueError('Matched signed placebo changed the correction magnitudes')
    unit = d0 / d0.norm().clamp_min(1e-10)
    return sham, unit*correction.norm()


@torch.no_grad()
def run():
    if (OUT/'result.json').exists():
        raise ValueError('Preserve completed projected decoder artifacts')
    spec = NativeFeatureContract()
    fit,cases = panels()
    reference = json.loads((PRIOR_VCOCO/'result.json').read_text())
    scale = torch.tensor(reference['target_contract']['full_train_variances']).sqrt().reshape(-1,1,1)
    spec.validate(scale.expand(SHAPE))
    atomic_json(OUT/'protocol.json', {'source_sha256':image_sha256(Path(__file__)),
        'native_contract':spec.fingerprint(),'original_fit':[r['id'] for r in fit],
        'panels':{p:[c['row']['id'] for c in cases if c['panel']==p] for p in sorted({c['panel'] for c in cases})},
        'sources':{str(p):image_sha256(p) for p in (PSV/'visual_decisions.json',NATURAL/'visual_decisions.json',
                                                   OUT/'held_precommit.json',OUT/'visual_decisions.json')},
        'amplitudes':AMPLITUDES,'calibration_max_fve_loss':MAX_CALIBRATION_FVE_COST,
        'scope':'Use 15 confirmed PSG TRAIN photos only to learn Qwen gradients at the graph-only midpoint, '
                'in the same fixed TRAIN-normalized native feature metric. Project the existing decoder role difference '
                'onto that gradient span or learn a graph-only ridge from signed symbolic differences to the donor gradients. '
                'Use six disjoint labeled V-COCO donors for one discrete amplitude per method, minimizing balanced actor '
                'logistic loss subject to a maximum 0.5-point FVE loss over the same base reconstruction. '
                'Freeze those amplitudes before scoring the two earlier natural panels and precommitted new object '
                'categories. Score exact full-field MSE and actual frozen Qwen response. Boxes and object names enter '
                'the external evaluation question only. No held gradients, activations or boxes enter the graph decoder. '
                'For the sign placebo and whole-direction control use the same per-case correction norm.'})
    features = torch.stack([feature_for(r,SOURCE,spec).levels for r in fit])
    values = multiply(natural_coefficients(fit,[(c['panel'],c['row'],c['foil'],None,None) for c in cases],
                                          reference['scores']['all_native_levels']),features)
    del features
    a,b = values['correct_graph'],values['swapped_graph']
    midpoint = (a+b)/2
    original = (a-b)/scale
    cfg = json.loads(SETTINGS.read_text())
    ctl = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,local_model_path=cfg['local_model_path'])
    basis = [c for c in cases if c['panel']=='basis']
    gradients,receipts = [], []
    for i,c in enumerate(basis):
        native = native_case(ctl,c,spec)
        g,margins = behavior_gradient(ctl,native,c['questions'],midpoint[i],scale)
        gradients.append(g)
        receipts.append({'id':c['row']['id'],'norm':float(g.norm()),'balanced_logits_by_order':margins})
        atomic_json(OUT/'state.json',{'stage':'basis','completed':i+1,'total':len(basis)})
    bank = Corrections(basis,torch.stack(gradients),original[:len(basis)])
    del gradients
    torch.save({'directions':bank.gradients,'projection_pinv':bank.project,'ridge_inverse':bank.reg_inverse,
                'keys':bank.keys,'signed_donors':bank.fitted_graphs,'normalization_median':bank.median,
                'donor_receipts':receipts},OUT/'gradient_basis.pt')
    calibration=[]
    held=[]
    for i,c in enumerate(cases[len(basis):],start=len(basis)):
        native = native_case(ctl,c,spec)
        update=bank.predict(c,original[i])
        reversed_ = bank.predict(c,original[i],swapped=True)
        if any(not torch.equal(v,-reversed_[k]) for k,v in update.items()):
            raise ValueError('The new graph decoder is not equivariant to the actor swap')
        base=mse(values['training_mean'][i],native.levels.float(),scale)
        if c['panel']=='calibration':
            choices = {f'{variant}_{t}':t*d for variant,d in update.items() for t in AMPLITUDES if t}
        else:
            if len(calibration)!=6:
                raise ValueError('Do not choose any amplitude from held behavior')
            choices={}
            for k,d in update.items():
                effect=selected[k]*d
                null,uniform=validate_controls(effect,original[i],c)
                choices.update({k:effect,k+'_sham':null,k+'_uniform':uniform})
        outcome=scores_for_fields(ctl,native,c,midpoint[i],original[i],choices,(a[i],b[i]),scale,base)
        record={'id':c['row']['id'],'family':c['row']['source_group'],'panel':c['panel'],'item':c['item'],
                'arms':outcome,'geometry_gap':c.get('geometry_gap'),'projection_fraction':
                    float(update['projected'].norm()/original[i].norm().clamp_min(1e-10))}
        if c['panel']=='calibration':
            calibration.append(record)
            atomic_json(OUT/'calibration_predictions.json',calibration)
            if len(calibration)==6:
                selected,curves=choose_scales(calibration)
                atomic_json(OUT/'locked_amplitudes.json',{'selected':selected,'curve':curves})
        else:
            held.append(record)
            atomic_json(OUT/'held_predictions.json',held)
        atomic_json(OUT/'state.json',{'stage':c['panel'],'completed':i+1,'total':len(cases)})
    result = {p:summary([r for r in held if r['panel']==p]) for p in sorted({r['panel'] for r in held})}
    atomic_json(OUT/'result.json',{'selected':selected,'panels':result,'calibration_limit':MAX_CALIBRATION_FVE_COST})
    atomic_json(OUT/'state.json',{'stage':'complete'})
    print(json.dumps({'selected':selected,'new_categories':result['new_categories']},indent=2))


if __name__=='__main__':
    torch.set_num_threads(6)
    run()

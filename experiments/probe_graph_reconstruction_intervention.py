"""Inject graph-only reconstructions into the frozen Qwen language model."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_scoped_role_readout import padded_box
from experiments.probe_crossed_natural_roles import locked as crossed_panel
from experiments.probe_natural_role_support_refit import OUT as NATURAL, graph_bank, reviewed
from experiments.probe_psg_spatial_factors import weights
from experiments.probe_scoped_role_residual import subtract_crossfit_baseline
from experiments.probe_vcoco_actor_readout import DESTINATION as PRIOR_VCOCO, xyxy
from experiments.probe_whatsup_centered_readout import Ridge
from experiments.probe_whatsup_joint import SOURCE as TABLETOP, photo_graph
from experiments.probe_whatsup_spatial import RECIPROCAL, symbols
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import SceneGraph

OUT = OUTPUT/'graph_reconstruction_intervention'
SHAPE = (4,144,2560)
ALTERNATIVES = ('in-front_of','left_of')
WORDS = {'behind':'behind','in-front_of':'in front of','left_of':'to the left of','right_of':'to the right of'}


def natural_rows():
    fit = crossed_panel()[0].train
    manifest = json.loads((PRIOR_VCOCO/'protocol.json').read_text())
    registry,metadata = reviewed()
    candidates = [('original_hard',r,SceneGraph.model_validate(f), case['item'],case['padded_boxes'])
                  for r,f,case in zip(manifest['held_rows'],manifest['foils'],manifest['geometry'],strict=True)]
    for r,foil in registry['fresh']:
        case = metadata[r['id']]
        boxes = [padded_box(xyxy(case['box_annotations'][key]['bbox'],case['size']),case['size'])
                 for key in ('holder','foil','item')]
        candidates.append(('fresh',r,foil,r['held_item'],boxes))
    photos = [*fit,*(row for _,row,_,_,_ in candidates)]
    if any(len({select(r) for r in photos}) != len(photos)
           for select in (lambda r:r['source_group'],lambda r:r['provenance']['image_sha256'])):
        raise ValueError('Natural fitting and evaluation must use distinct families and image bytes')
    return fit,candidates


def natural_coefficients(fit,cases,reference):
    rows = [*fit,*(r for _,r,_,_,_ in cases)]
    graphs = [SceneGraph.model_validate(r['graph']) for r in rows] + [foil for _,_,foil,_,_ in cases]
    n = len(fit)
    train,query,swapped = torch.arange(n),torch.arange(n,len(rows)),torch.arange(len(rows),len(graphs))
    banks = graph_bank(graphs,train)
    folds = torch.tensor([int.from_bytes(sha256(r['source_group'].encode()).digest()[:4],'big')%4 for r in fit])
    location = banks['location']
    alpha = reference['anchor_ridge']
    location_coef = weights(location,train,query,alpha)
    if not torch.equal(location_coef,weights(location,train,swapped,alpha)):
        raise ValueError('Holder edits must leave the location prediction identical')
    residual = subtract_crossfit_baseline(location,train,folds,alpha)
    result = {'training_mean':torch.full_like(location_coef,1./n),'location':location_coef}
    for scope,label in [('unbound_interaction','blind'),('interaction','correct_graph')]:
        hp = reference['scopes'][scope]
        predictor = lambda indices: location_coef + hp['residual_amplitude'] * (
            weights(banks[scope],train,indices,hp['alpha']) @ residual)
        a,b = predictor(query),predictor(swapped)
        result[label] = a
        if label=='blind' and not torch.equal(a,b):
            raise ValueError('The two graph codes changed the actor-blind tensor')
        if label=='correct_graph':
            result['swapped_graph'] = b
    if any((v.sum(1)-1.).abs().max().item()>1e-10 for v in result.values()):
        raise ValueError('The prediction must be an affine map from fit targets')
    return result


def multiply(coefficients,features):
    arrays = torch.cat([v for v in coefficients.values()]).float()
    out = torch.empty((len(arrays),features[0].numel()),dtype=torch.float32)
    # Use bounded chunks and build each contiguous matrix directly from the cached native BF16.
    targets = features.flatten(1)
    for i in range(0,targets.shape[1],32768):
        block = targets[:,i:i+32768].contiguous().float()
        out[:,i:i+block.shape[1]] = arrays @ block
    return {key:part.reshape(-1,*SHAPE) for key,part in zip(coefficients,out.split(
            [len(v) for v in coefficients.values()]),strict=True)}


def table_inputs():
    primary = TABLETOP/'inventory_search'/'protocol.json'
    refit = TABLETOP/'inventory_search_readout'/'mover_support'/'protocol.json'
    protocol = json.loads(primary.read_text())
    trained = json.loads(refit.read_text())
    fit = trained['matched_support_fit']
    all_rows = [row for p in protocol['panels'].values() for row in p]
    groups = sorted({r['family'] for r in all_rows})
    lookup = {(r['family'],r['predicate']):r for r in all_rows}
    held = [(lookup[fam,ALTERNATIVES[i%2]],lookup[fam,RECIPROCAL[ALTERNATIVES[i%2]]])
            for i,fam in enumerate(groups)]
    if {r['family'] for r in fit} & set(groups):
        raise ValueError('A tabletop intervention family occurs in the fit')
    cache_path = TABLETOP/'qwen_native.pt'
    if image_sha256(cache_path) != trained['cache_sha256'] or trained['cache_sha256']!=protocol['cache_sha256']:
        raise ValueError('Frozen tabletop target cache hash differs')
    cache = torch.load(cache_path,map_location='cpu',mmap=True,weights_only=True)
    if any(cache['sha256'][r['cache_index']] != r['sha256'] for r in fit+[r for pair in held for r in pair]):
        raise ValueError('Fit and evaluation rows must match the registered native visual feature bank')
    full = Ridge([symbols(photo_graph(r),'bound_edge') for r in fit],True)
    bag = Ridge([symbols(photo_graph(r),'inventory') for r in fit],True)
    first,second = ([photo_graph(p[i]) for p in held] for i in (0,1))
    coeff = {'correct_graph':full.coefficients([symbols(g,'bound_edge') for g in first]),
             'swapped_graph':full.coefficients([symbols(g,'bound_edge') for g in second]),
             'blind':bag.coefficients([symbols(g,'inventory') for g in first])}
    if not torch.equal(coeff['blind'],bag.coefficients([symbols(g,'inventory') for g in second])):
        raise ValueError('The tabletop inverse edge changed the inventory prediction')
    return held,cache,multiply(coeff,cache['targets'][[r['cache_index'] for r in fit]]),len(fit)


def log_odds(controller, native, prompts, levels):
    tokenizer = controller.processor.tokenizer
    letters = [tokenizer.encode(x,add_special_tokens=False) for x in ('A','B')]
    if any(len(x)!=1 for x in letters) or letters[0]==letters[1]:
        raise ValueError('Both choices must be separate native tokens')
    ids = [x[0] for x in letters]
    predictions = {key:[] for key in levels}
    for i,prompt in enumerate(prompts):
        original = controller.retask(native.latents,prompt)
        inputs = {key:v.to(controller.device) for key,v in original.tensors.items()}
        for key,array in levels.items():
            array = array.to(dtype=native.levels.dtype)
            if tuple(array.shape) != SHAPE or not torch.isfinite(array).all():
                raise ValueError(f'Invalid intervention tensor at {key}')
            context = replace(original,pooled=array[0],deepstack=list(array[1:]))
            with controller.cached_vision(context):
                hidden = controller.model.model(**inputs,pixel_values=torch.zeros(1,device=controller.device),
                    use_cache=False,return_dict=True).last_hidden_state[0,-1]
                scores = controller.model.lm_head(hidden)[ids].float()
            if controller.last_vision_cache_calls != 1:
                raise ValueError('The frozen model must consume the intervention tensor exactly once')
            predictions[key].append(float((scores[0]-scores[1]) * (1 if i==0 else -1)))
    return {k:{'mean':sum(v)/2.,'by_order':v} for k,v in predictions.items()}


def prompts(question,correct,foil):
    return [f'{question} A: {a}. B: {b}. Answer A or B.' for a,b in [(correct,foil),(foil,correct)]]


def arms_for(native, graph, alternate):
    actual = native.levels.float()
    delta = graph['correct_graph']-graph['swapped_graph']
    return graph|{'actual':actual,'zero':torch.zeros_like(actual),'other_actual':alternate,
                  'actual_plus_half_delta':actual+delta/2.,'actual_minus_half_delta':actual-delta/2.}


def summary(rows):
    def effect(a,b):
        data = [{'family':r['family'],'one':1,'delta':r['scores'][a]['mean']-r['scores'][b]['mean']} for r in rows]
        values = [r['delta'] for r in data]
        return family_interval(data,'delta','one',SEED,4000)|{'positive_tied_negative':[
            sum(v>1e-8 for v in values),sum(abs(v)<=1e-8 for v in values),sum(v< -1e-8 for v in values)]}
    return {'n':len(rows),
            'correct_tie_wrong':{name:[sum(r['scores'][name]['mean']>0 for r in rows),
                sum(r['scores'][name]['mean']==0 for r in rows),sum(r['scores'][name]['mean']<0 for r in rows)]
                for name in rows[0]['scores']},
            'graph_flip_both_correct':sum(r['scores']['correct_graph']['mean'] > 0 > r['scores']['swapped_graph']['mean'] for r in rows),
            'graph_direction_delta_nats':effect('correct_graph','swapped_graph'),
            'hybrid_direction_delta_nats':effect('actual_plus_half_delta','actual_minus_half_delta'),
            'actual_minus_replacement_nats':effect('actual','other_actual')}


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=False)
    spec = NativeFeatureContract()
    fit,cases = natural_rows()
    table,cache,table_values,table_fit_count = table_inputs()
    path = PRIOR_VCOCO/'result.json'
    reference = json.loads(path.read_text())
    controls = reference['scores']['all_native_levels']
    atomic_json(OUT/'protocol.json',{'source_sha256':image_sha256(Path(__file__)),'target_contract':spec.fingerprint(),
        'original_natural_fit':len(fit),'tabletop_fit':table_fit_count,
        'original_result_sha256':image_sha256(path),
        'natural_held':[(panel,row['id']) for panel,row,_,_,_ in cases],
        'tabletop_held':[(a['name'],b['name']) for a,b in table],
        'scope':'Use the untouched 256-family natural fit and retained tabletop role-supported fit. The full graph-only '
                'reconstruction, graph with a swapped role, actor-blind reconstruction, registered image activation and '
                'visual baselines are interventions at the actual Qwen visual input. Compare log odds in both option '
                'orders. Natural questions supply the candidate boxes and an item label, outside the decoder. Tabletop '
                'questions supply the names of both objects. Centered plus/minus half-difference on the original '
                'activation is an additional local sensitivity test. This hybrid uses a raw feature path and is not a '
                'strict bottleneck reconstruction. The natural unrelated control uses a same-category photo from a '
                'separate family and the tabletop control the physically inverted sibling. All panels are previously inspected.'})
    features = torch.stack([feature_for(r,SOURCE,spec).levels for r in fit])
    natural = multiply(natural_coefficients(fit,cases,controls),features)
    del features
    controller = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                               local_model_path=json.loads(SETTINGS.read_text())['local_model_path'])
    actual = [feature_for(r,NATURAL,spec) for _,r,_,_,_ in cases]
    variance = torch.tensor(reference['target_contract']['full_train_variances']).reshape(-1,1,1)
    previous = json.loads((NATURAL/'result.json').read_text())['targets']['all_native_levels']['arms']['original']
    known_losses = {r['id']:(r['actual'],r['foil']) for p in ('fresh_vcoco','known_vcoco')
                    for r in previous['interaction'][p]['records']}
    known_decoder = (('correct_graph',0),('swapped_graph',1))
    replay = max(abs(float(((natural[scope][j]-actual[j].levels.float()).square()/variance).mean()) -
                         known_losses[row['id']][idx])
                 for j,(_,row,_,_,_) in enumerate(cases) for scope,idx in known_decoder)
    if replay > 3e-6:
        raise ValueError(f'Reconstructing raw levels did not replay the prior native loss: {replay}')
    records = []
    for i,(panel,row,_,item,boxes) in enumerate(cases):
        eligible = [j for j,(p,_,_,label,_) in enumerate(cases) if label==item and p==panel and j!=i]
        if not eligible:
            eligible = [j for j,(_,_,_,label,_) in enumerate(cases) if label==item and j!=i]
        other = min(eligible,key=lambda j:(j-i)%len(cases))
        first,second,_ = [[round(v*1000) for v in box] for box in boxes]
        text = prompts(f'Which of these two people is visibly gripping the {item}? Coordinates are normalized to 0–1000.',
                       f'person in {first}',f'person in {second}')
        scores = log_odds(controller,actual[i],text,arms_for(actual[i],{k:v[i] for k,v in natural.items()},
                                                            actual[other].levels))
        records.append({'panel':panel,'id':row['id'],'family':row['source_group'],'pixel_sha256':actual[i].image_sha256,
                        'replacement':cases[other][1]['id'],'prompts':text,'scores':scores})
        atomic_json(OUT/'natural_predictions.json',records)
        atomic_json(OUT/'state.json',{'stage':'natural','done':i+1,'total':len(cases)})
    staged=[]
    for i,(row,opposite) in enumerate(table):
        native = extract_native_features(controller,TABLETOP/'pixels'/row['name'],spec)
        if native.image_sha256!=row['sha256'] or not torch.equal(native.levels,cache['targets'][row['cache_index']]):
            raise ValueError('The controlled photo did not replay its frozen input activation')
        item,anchor = row['moving_label'],row['anchor_label']
        text = prompts(f'Where is the {item} in this tabletop photograph?',f'{WORDS[row["predicate"]]} the {anchor}',
                       f'{WORDS[opposite["predicate"]]} the {anchor}')
        scores = log_odds(controller,native,text,arms_for(native,{k:v[i] for k,v in table_values.items()},
                                                        cache['targets'][opposite['cache_index']]))
        staged.append({'panel':'tabletop','id':row['name'],'family':row['family'],'pixel_sha256':native.image_sha256,
                       'replacement':opposite['name'],'prompts':text,'scores':scores})
        atomic_json(OUT/'tabletop_predictions.json',staged)
        atomic_json(OUT/'state.json',{'stage':'tabletop','done':i+1,'total':len(table)})
    groups = {p:summary([r for r in records if r['panel']==p]) for p in ('fresh','original_hard')}
    groups['all_natural'] = summary(records)
    groups['tabletop'] = summary(staged)
    atomic_json(OUT/'result.json',{'maximum_original_natural_loss_replay_error':replay,'panels':groups})
    atomic_json(OUT/'state.json',{'stage':'complete'})


if __name__=='__main__':
    torch.set_num_threads(6)
    run()

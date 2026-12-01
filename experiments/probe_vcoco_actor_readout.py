"""Score newly verified V-COCO holder swaps with unchanged natural training data."""
from dataclasses import replace
import json
from pathlib import Path

import torch

from experiments.calibrate_relational_target import SOURCE
from experiments.prepare_crossed_natural_roles import OUT as FIT_SOURCE
from experiments.prepare_scoped_role_readout import padded_box, scoped_graph
from experiments.probe_contextual_role_target import Panel
from experiments.probe_crossed_natural_roles import relative_box,scores_for
from experiments.probe_hard_crossed_roles import verify_fit
from experiments.probe_role_factor_support import build
from experiments.probe_scoped_role_readout import normalized_targets
from experiments.screen_vcoco_actor_candidates import OUT
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import Edge, Node, SceneGraph

DESTINATION = OUT/'frozen_readout'
ACTOR_ATTRIBUTES = {
    366948: (['gray shirt'],['white shirt']),
    502517: (['blue helmet'],['catcher mask']),
    503689: (['black helmet'],['blond hair']),
}


def xyxy(box,size):
    x,y,w,h = box
    width,height = size
    return (max(0,x/width),max(0,y/height),min(1,(x+w)/width),min(1,(y+h)/height))


def prepare():
    screen = OUT/'screen.json'
    receipt = OUT/'review_manifest.json'
    decisions = OUT/'visual_decisions.json'
    rows = {r['image_id']:r for r in json.loads(screen.read_text())['candidates']}
    r = json.loads(receipt.read_text())
    verified = json.loads(decisions.read_text())
    if r['screen_sha256']!=image_sha256(screen) or verified['source_sha256']!=image_sha256(receipt):
        raise ValueError('V-COCO screen and image decisions differ')
    paths = {x['image_id']:x['path'] for x in r['images']}
    hold = []
    foils = []
    metadata = []
    for v in verified['records']:
        if not v['verified']:
            continue
        image_id = v['image_id']
        source = rows[image_id]
        candidate, = source['choices']
        size = tuple(source['size'])
        attributes = ACTOR_ATTRIBUTES[image_id]
        boxes = [xyxy(candidate[k]['bbox'],size) for k in ('holder','foil','item')]
        nodes = [Node(id=f'p{i}',label='person',attributes=a,box=b) for i,(a,b) in enumerate(zip(attributes,boxes[:2],strict=True))]
        item = candidate['item_label']
        nodes.append(Node(id='object',label=item,box=boxes[2]))
        true,wrong = [scoped_graph(SceneGraph(nodes=nodes,edges=[Edge(source=f'p{i}',target='object',
                               predicate='holding')]),size) for i in (0,1)]
        photo = Path(paths[image_id])
        if image_sha256(photo)!=source['registered_pixel_sha256']:
            raise ValueError('The registered unchanged pixels differ from review')
        row = {'id':f'vcoco:{image_id}','source_group':source['family'],'graph':true.model_dump(),
               'provenance':{'image_sha256':source['registered_pixel_sha256'],'dataset':'vcoco'},
               'registered_pixels':str(photo),'image_path':str(photo)}
        hold.append(row)
        foils.append(wrong)
        metadata.append({'item':item,'padded_boxes':[padded_box(b,size) for b in boxes],
            'distance_gap':candidate['foil_center_distance']-candidate['holder_center_distance']})
    original = FIT_SOURCE/'protocol.json'
    fit = json.loads(original.read_text())['fit']
    if {r['source_group'] for r in hold}&{r['source_group'] for r in fit}:
        raise ValueError('A new V-COCO family overlaps the existing natural fit')
    panel = Panel('vcoco',SOURCE,DESTINATION/'protocol.json',fit,hold,[],foils,['holding']*len(hold),paired=True)
    atomic_json(panel.manifest,{'sources':{str(p):image_sha256(p) for p in (screen,receipt,decisions,original)},
        'held_rows':hold,'foils':[g.model_dump() for g in foils],'geometry':metadata,
        'fit_families':len(fit),'attributes':ACTOR_ATTRIBUTES,
        'scope':'Reuse the original 256 TRAIN natural families and exact fixed fitted objective. '
                'Only the three visually confirmed supplied actor swaps are evaluated. Geometry remains '
                'external to the graph. Its only location inputs are the existing third-of-image symbols.'})
    return panel,metadata


def geometry_controls(panel,metadata):
    x = torch.tensor([relative_box(*p) for r in panel.train if r['fit_role']=='holding'
                      for p in r['geometry_positive_pairs']],dtype=torch.float64)
    mean = x.mean(0)
    inv = x.var(0,unbiased=False).clamp_min(.01).reciprocal()
    records = []
    for r,case in zip(panel.transfer,metadata,strict=True):
        a,b,item = case['padded_boxes']
        f = torch.tensor([relative_box(p,item) for p in (a,b)],dtype=torch.float64)
        error = ((f-mean).square()*inv).sum(1)
        margin = float(error[1]-error[0])
        gap = case['distance_gap']
        records.append({'id':r['id'],'family':r['source_group'],'predicate':'holding','near':True,
                        'distance_gap':gap,'geometry_margin':margin,'distance_correct':.5 if gap==0 else float(gap>0),
                        'geometry_correct':.5 if margin==0 else float(margin>0),'total':1})
    return records


def boxed_choice(controller,native,item,boxes):
    tokens = [controller.processor.tokenizer.encode(x,add_special_tokens=False) for x in 'AB']
    if any(len(x)!=1 for x in tokens):
        raise ValueError('Assisted options require one unique token each')
    token_ids = [x[0] for x in tokens]
    outputs = {'actual':[],'zero_image_features':[]}
    left,right,_ = [[round(v*1000) for v in box] for box in boxes]
    for reverse in (False,True):
        a,b = (right,left) if reverse else (left,right)
        prompt = f'Which of these two people is visibly gripping the {item}? A: person in {a}. B: person in {b}. Coordinates are normalized to 0–1000. Answer A or B.'
        context = controller.retask(native.latents,prompt)
        blank = replace(context,pooled=torch.zeros_like(context.pooled),
                        deepstack=[torch.zeros_like(x) for x in context.deepstack])
        for label,state in (('actual',context),('zero_image_features',blank)):
            inputs = {k:v.to(controller.device) for k,v in state.tensors.items()}
            with controller.cached_vision(state):
                h = controller.model.model(**inputs,pixel_values=torch.zeros(1,device=controller.device),
                                             use_cache=False,return_dict=True).last_hidden_state[0,-1]
            scores = controller.model.lm_head(h)[token_ids].float()
            outputs[label].append(float((scores[0]-scores[1])*(-1 if reverse else 1)))
    return {k:{'correct_first_order_adjusted_log_odds':sum(v)/2,'by_option_order':v} for k,v in outputs.items()}


@torch.inference_mode()
def run():
    DESTINATION.mkdir(exist_ok=False)
    panel,metadata = prepare()
    kernels,projection = build(panel)
    geo = geometry_controls(panel,metadata)
    spec = NativeFeatureContract()
    settings = json.loads(SETTINGS.read_text())
    controller = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                               local_model_path=settings['local_model_path'])
    records,answers = {},{}
    for row,case in zip(panel.transfer,metadata,strict=True):
        target = extract_native_features(controller,Path(row['registered_pixels']),spec)
        records[row['provenance']['image_sha256']] = target
        answers[row['id']] = boxed_choice(controller,target,case['item'],case['padded_boxes'])
    del controller
    torch.cuda.empty_cache()

    def read(row, source, contract):
        key = row['provenance']['image_sha256']
        return records[key] if key in records else feature_for(row,source,contract)

    normalized,contract = normalized_targets(panel.rows,len(panel.train),read_features=read)
    baseline = json.loads((FIT_SOURCE/'scored'/'qwen_result.json').read_text())['scores']
    scores = {k:scores_for(v,panel,kernels,geo) for k,v in normalized.items()}
    for k,v in scores.items():
        verify_fit(baseline[k],v)
    atomic_json(DESTINATION/'result.json',{'exact_prior_fit_replay':True,'target_contract':contract,
        'scores':scores,'projection':projection,'geometry':geo,'boxed_choice':answers})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

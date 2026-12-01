"""Evaluate graph reconstruction on visually locked, independent reciprocal handovers."""
from collections import defaultdict
from hashlib import sha256
import json
from math import dist
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

from experiments.prepare_genoa_handover import DESTINATION, frame_at
from experiments.probe_contextual_role_target import PROMPT, final_prefill, verify_pixels
from experiments.probe_phase_matched_handover import ci
from experiments.probe_phase_matched_residual import compare, pair_matrix
from experiments.probe_physical_handover import grams, normalized_gram, squared_distance, symbol_views
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import Edge, Node, SceneGraph

OUT = DESTINATION/'analysis'
SIDES = ('left','right')
PHASES = ('approach','retreat')
QUESTION = ('Which person is visibly supporting the green mug with their hand? '
            'A: the person on the {first}. B: the person on the {second}. Answer A or B.')


def graph_for(holder: str, location: tuple[int,int], item: str = 'green mug') -> SceneGraph:
    x,y = location
    nodes = [Node(id=side,label='person') for side in SIDES]
    nodes.extend([Node(id='item',label=item),
                  Node(id='cell',label=f'image horizontal band {x+1} of 12, vertical band {y+1} of 4')])
    edges = [Edge(source='left',predicate='left of',target='right'),
             Edge(source='item',predicate='located in',target='cell'),
             Edge(source=holder,predicate='holding',target='item')]
    return SceneGraph(nodes=nodes,edges=edges)


def load_rows(review_dir: Path = DESTINATION, output: Path = OUT, item: str = 'green mug',
              configurations: tuple[int,int] = (8,24)) -> tuple[dict,list[dict]]:
    precommit = review_dir/'analysis_precommit.json'
    lock = json.loads((review_dir/'grip_lock.json').read_text())
    if sha256(precommit.read_bytes()).hexdigest()!=lock['precommit_sha256']:
        raise ValueError('The fixed feature and analysis protocol changed after visual review')
    protocol = json.loads(precommit.read_text())
    manifest = DESTINATION/'clip_provenance.json'
    if sha256(manifest.read_bytes()).hexdigest()!=protocol['clip_manifest_sha256']:
        raise ValueError('The reviewed source catalog changed')
    clips = json.loads(manifest.read_text())['records']
    lookup = {(r['family'],r['configuration']):r for r in clips}
    frames = output/'frames'
    frames.mkdir()
    family_conditions = defaultdict(set)
    verified = set()
    for record in lock['photos']:
        family, configuration = record['family'], record['configuration']
        clip = lookup[family,configuration]
        source = Path(clip['path'])
        if image_sha256(source)!=clip['sha256']:
            raise ValueError(f'Changed reviewed RGB clip {source}')
        phase, holder = record['position'],record['holder']
        if (phase,holder) in family_conditions[family] or phase not in PHASES or holder not in SIDES:
            raise ValueError(f'Duplicate or invalid reviewed condition in {family}')
        family_conditions[family].add((phase,holder))
        if clip['item']!=item or configuration not in configurations or not 0<=record['frame']<clip['frames']:
            raise ValueError(f'Unexpected source take in {family}')
        if (holder=='left')!=((configuration==configurations[0])==(phase=='approach')):
            raise ValueError(f'Clip direction conflicts with reviewed hold in {family}')
        width,height = clip['size_px']
        x,y = record['center_px']
        if not 0<=x<width or not 0<=y<height:
            raise ValueError(f'Clicked center outside the take in {family}')
        cell = (int(12*x/width),int(4*y/height))
        correct = graph_for(holder,cell,item)
        wrong = graph_for(SIDES[1-SIDES.index(holder)],cell,item)
        canonical = canonical_graph_json(correct)
        if (canonical==canonical_graph_json(wrong)
                or symbol_views(correct)['actor_blind']!=symbol_views(wrong)['actor_blind']
                or symbol_views(correct)!=symbol_views(SceneGraph.model_validate_json(canonical))):
            raise ValueError('The actor foil changed non-role information or became isomorphic')
        data = frame_at(source,record['frame'])
        path = frames/f'{family}_{configuration}_{record["frame"]:03d}.png'
        Image.fromarray(data).save(path)
        with Image.open(path) as saved:
            if not np.array_equal(np.asarray(saved),data) or saved.size!=(width,height):
                raise ValueError(f'Input pixel export differed from the full source frame {path}')
        row = record | {'path':str(path),'sha256':image_sha256(path),'source':str(source),'item':item,
                        'graph':canonical,'graph_cell':cell,'size_px':[width,height]}
        verified.add(row['sha256'])
        record.update(row)
    if (len(verified)!=len(lock['photos']) or len(family_conditions)<4
            or any(len(c)!=len(PHASES)*len(SIDES) for c in family_conditions.values())):
        raise ValueError('Every participant pair needs four different pixels, with both roles in both phases')
    return lock, lock['photos']


@torch.inference_mode()
def extract(rows: list[dict], state_path: Path, question: str = QUESTION) -> tuple[dict,list[dict],list[dict]]:
    contract = NativeFeatureContract()
    options = json.loads(SETTINGS.read_text())
    qwen = LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                        local_model_path=options['local_model_path'])
    tokens = [qwen.processor.tokenizer.encode(c,add_special_tokens=False) for c in ('A','B')]
    if any(len(t)!=1 for t in tokens) or tokens[0]==tokens[1]:
        raise ValueError('The fixed actor prompt requires distinct native single-token options')
    a,b = (t[0] for t in tokens)
    targets, guesses, proofs = defaultdict(list), [], []
    check_positions = {0,len(rows)//2,len(rows)-1}
    for i,row in enumerate(rows):
        path = Path(row['path'])
        if image_sha256(path)!=row['sha256']:
            raise ValueError(f'Prepared frame changed {path}')
        record = extract_native_features(qwen,path,contract)
        if i in check_positions:
            proofs.append(verify_pixels(qwen,record,path,contract))
        with Image.open(path) as frame:
            small = cv2.resize(np.asarray(frame),(32,18),interpolation=cv2.INTER_AREA)
        tensors = {'native_full':record.levels,'contextual_prefill':final_prefill(qwen,record,PROMPT)[None],
                   'coarse_rgb':torch.as_tensor(small).flatten().float()[None]/255.,
                   'item_center_geometry':torch.tensor(row['center_px'],dtype=torch.float32)[None]}
        for name,value in tensors.items():
            targets[name].append(value)
        order_scores = []
        for first,second in (SIDES,tuple(reversed(SIDES))):
            hidden = final_prefill(qwen,record,question.format(first=first,second=second))
            logits = qwen.model.lm_head(hidden.to(device=qwen.device,dtype=qwen.model.dtype)).float()
            order_scores.append(float(logits[b]-logits[a]) if first=='left' else float(logits[a]-logits[b]))
        score = sum(order_scores)/len(order_scores)
        guesses.append({'family':row['family'],'phase':row['position'],'holder':row['holder'],'total':1,
                        'right_minus_left':score,'order_scores':order_scores,
                        'correct':.5 if score==0 else float((score>0)==(row['holder']=='right'))})
        if i%4==0 or i+1==len(rows):
            atomic_json(state_path,{'stage':'extracting','records':i+1,'total':len(rows)})
    return {name:torch.stack(v) for name,v in targets.items()},guesses,proofs


def paired_geometry(rows: list[dict], near: float) -> list[dict]:
    positions = {(r['family'],r['position'],r['holder']):r for r in rows}
    scores = []
    for family,phase,_ in sorted(positions)[::2]:
        x,y = (positions[family,phase,side] for side in SIDES)
        shift = dist(x['center_px'],y['center_px'])
        scores.append({'family':family,'phase':phase,'displacement_px':shift,
                       'same_location':x['graph_cell']==y['graph_cell'], 'near':shift<=near,
                       'right_x_minus_left_x':y['center_px'][0]-x['center_px'][0]})
    return scores


def activation_ordering(rows: list[dict], target: torch.Tensor) -> dict:
    channel_grams = grams(target)
    families,diff = pair_matrix(rows)
    index = {(r['family'],r['position'],r['holder']):i for i,r in enumerate(rows)}
    records = []
    for group in sorted(set(families)):
        fit = torch.tensor([i for i,r in enumerate(rows) if r['family']!=group])
        gram = normalized_gram(channel_grams,fit)
        direction = diff[[f!=group for f in families]].mean(0)
        by_side = {side:[index[group,p,side] for p in PHASES] for side in SIDES}
        same_actor_motion = sum(squared_distance(gram,*p) for p in by_side.values())/len(SIDES)
        for phase in PHASES:
            a,b = (index[group,phase,side] for side in SIDES)
            signed = float((gram[b]-gram[a])@direction)
            role_move = squared_distance(gram,a,b)
            records.append({'family':group,'phase':phase,'total':1,'margin':signed,'accuracy':.5 if signed==0 else float(signed>0),
                            'switch_distance':role_move,'same_holder_distance':same_actor_motion,
                            'switch_minus_same_holder_distance':role_move-same_actor_motion})
    return {'pooled_ordering':ci(records,'accuracy'),'approach_ordering':ci([r for r in records if r['phase']=='approach'],'accuracy'),
            'switch_minus_same_holder_distance':ci(records,'switch_minus_same_holder_distance'),'records':records}


def compare_targets(rows, targets, near_keys):
    near = [i for i,r in enumerate(rows) if (r['family'],r['position']) in near_keys]
    scores = {}
    for name,value in targets.items():
        ranks = activation_ordering(rows,value)
        near_ranks = [r for r in ranks['records'] if (r['family'],r['phase']) in near_keys]
        entry = {'activation_ordering':ranks,'near_ordering_with_full_fit':ci(near_ranks,'accuracy') if near_ranks else None,
                 'all_frames_reconstruction':compare(rows,value)}
        if len({r[0] for r in near_keys})>=4:
            entry['near_refit_reconstruction'] = compare([rows[i] for i in near],value[near])
        scores[name] = entry
    return scores


def run() -> dict:
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    lock,rows = load_rows()
    geometry = paired_geometry(rows,lock['near_displacement_threshold_px'])
    near_keys = {(r['family'],r['phase']) for r in geometry if r['near'] and r['same_location']}
    atomic_json(OUT/'protocol.json',{'scope':'Full original RGB frames with no shifting, masking or overlays.',
                                    'unchanged_full_contract':NativeFeatureContract().fingerprint(),
                                    'near_location_keys':sorted(near_keys),'geometry':geometry,'rows':rows})
    targets,choices,proofs = extract(rows,OUT/'state.json')
    torch.save({'image_sha256':[r['sha256'] for r in rows],**targets},OUT/'targets.pt')
    atomic_json(OUT/'actor_choices.json',{'question':QUESTION,'summary':ci(choices,'correct'),'records':choices})
    atomic_json(OUT/'raw_prefill_proof.json',proofs)
    scores = compare_targets(rows,targets,near_keys)
    result = {'records':len(rows),'participant_pairs':len({r['family'] for r in rows}),'near_pairs':len(near_keys),
              'geometry':geometry,'actor_choices':ci(choices,'correct'),'scores':scores,'seconds':time.monotonic()-started}
    atomic_json(OUT/'result.json',result)
    atomic_json(OUT/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({name:{'ordering':score['activation_ordering']['pooled_ordering'],
                            'over_actor_blind':score['all_frames_reconstruction']['absolute_vs_blind'],
                            'paired_fve':score['all_frames_reconstruction']['contrast_fve']}
                      for name,score in result['scores'].items()},indent=2))

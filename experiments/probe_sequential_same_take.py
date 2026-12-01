"""Score native reconstruction and role changes in continuous Cornell handovers."""
import json
from math import hypot
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from experiments.prepare_genoa_handover import frame_at
from experiments.prepare_scoped_role_readout import GRID, SITE
from experiments.prepare_sequential_handover_review import DESTINATION, REVIEW_CROP
from experiments.probe_contextual_role_target import final_prefill, verify_pixels
from experiments.probe_genoa_handover import extract, graph_for
from experiments.probe_genoa_motion_control import cell, score, score_reward
from experiments.probe_phase_matched_handover import ci
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_features import NativeFeatureContract, extract_native_features


OUT = DESTINATION/'same_take_motion'
OFFSETS = (0,4,8,12,20,30)
TILE = (240,145)
STRIDE = 169
TOP = 20
MIN_DIRECTION_COS = .70
PRIMARY_LIMIT = 96.0
QUESTION = ('Which person is visibly supporting the cardboard box with their hands? '
            'A: the person on the {first}. B: the person on the {second}. Answer A or B.')
QUERY_TARGET = 'Which person is visibly supporting the cardboard box? Answer using only the word left or right.'


def prepare():
    OUT.mkdir(exist_ok=False)
    sources, clips = {}, []
    for split, before, after in [('unshelving','right','left'),('shelving','left','right')]:
        root = DESTINATION if split=='unshelving' else DESTINATION/'shelving'
        provenance = root/'clip_provenance.json'
        review = root/'box_review/visual_review.json'
        for path in (provenance,review):
            sources[str(path)] = image_sha256(path)
        anchors = json.loads(review.read_text())['reviews']
        for clip in json.loads(provenance.read_text())['records']:
            family = clip['participant_family']
            if image_sha256(Path(clip['path']))!=clip['sha256']:
                raise ValueError(f'Changed source clip: {family}, {split}')
            canvas = Image.new('RGB',(len(OFFSETS)*TILE[0],2*STRIDE),'#eeeeea')
            title = ImageDraw.Draw(canvas)
            candidates = {}
            for y,(holder,direction) in enumerate(((before,-1),(after,1))):
                anchor = anchors[family][f'{holder}_sole_candidate']
                candidates[holder] = []
                for x,offset in enumerate(OFFSETS):
                    frame = anchor+direction*offset
                    if not 0<=frame<clip['frame_count']:
                        continue
                    rgb = frame_at(clip['path'],frame)
                    image = Image.fromarray(rgb).crop(REVIEW_CROP).resize(TILE)
                    sx,sy = x*TILE[0],y*STRIDE+TOP
                    canvas.paste(image,(sx,sy))
                    title.text((sx+3,sy-17),f'{holder} frame {frame} / offset {offset}',fill='black')
                    candidates[holder].append({'frame':frame,'offset':offset,'origin':[sx,sy]})
            key = f'{split}_{family}'
            sheet = OUT/f'{key}.jpg'
            canvas.save(sheet,quality=95)
            clips.append({'id':key,'family':family,'task':split,'before':before,'after':after,
                          'source':clip['path'],'source_sha256':clip['sha256'],
                          'sheet':str(sheet),'sheet_sha256':image_sha256(sheet),'candidates':candidates})
    atomic_json(OUT/'precommit.json',{'source_manifests':sources,'clips':clips,'native_contract':NativeFeatureContract().fingerprint(),
        'scope':'Compare the same physical box, camera and continuous take. Only reviewed sole grips enter. The first '
                'column fixes already reviewed opposite-holder anchors. The other columns are same-holder proposals. '
                'Use source RGB without crop, edits or overlays for model input. Group both tasks by participant pair. '
                'The graph contains two persons, their order, the box, its readable location cell and its holder. '
                'Neither center coordinates, timing, view nor RGB cross the graph bottleneck.',
        'strict':'Two anchors and one same-holder control must share the same 12 by 4 box location, an opposite-holder '
                 'center shift at most 96 px, displacement magnitude difference at most max(16 px, 25%), and '
                 'cosine at least 0.70 in temporally forward displacement. Report coverage even if zero.',
        'diagnostic':'Select nearest displacement magnitude across separation directions when available, allowing the '
                     'same tolerance but different graph cells; adjust the graph cell to measured location. Full '
                     'native and contextual activations, one fixed native cell, coarse RGB, and box-center geometry. '
                     'Check held-participant graph-only rewards and motion specificity. Four participant folds are '
                     'a diagnostic, not sufficient by themselves for natural scaling.'})


def marked_center(mark, candidate, *, crop=REVIEW_CROP, tile=TILE):
    x,y,w,h = crop
    sx,sy = candidate['origin']
    u,v = mark[0]-sx,mark[1]-sy
    if not 0<=u<tile[0] or not 0<=v<tile[1]:
        raise ValueError(f'Mark does not fall in its review tile: {mark}, {candidate}')
    return [round(x+u*(w-x)/tile[0]),round(y+v*(h-y)/tile[1])]


def displacement(a, b):
    return [v-u for u,v in zip(a,b,strict=True)]


def cosine(a, b):
    return sum(u*v for u,v in zip(a,b,strict=True))/max(hypot(*a)*hypot(*b),1e-9)


def load_locked():
    protocol_file,review = OUT/'precommit.json',OUT/'grip_marks.json'
    protocol = json.loads(protocol_file.read_text())
    decisions = json.loads(review.read_text())
    if set(decisions)!={r['id'] for r in protocol['clips']}:
        raise ValueError('Every locked source take requires visual decisions')
    for path,digest in protocol['source_manifests'].items():
        if image_sha256(Path(path))!=digest:
            raise ValueError(f'Changed review manifest: {path}')
    extracted = OUT/'frames'
    extracted.mkdir(exist_ok=False)
    anchors, controls, pairs, geometry = [],[],[],[]
    for clip in protocol['clips']:
        if image_sha256(Path(clip['source']))!=clip['source_sha256'] or image_sha256(Path(clip['sheet']))!=clip['sheet_sha256']:
            raise ValueError(f'Changed source footage for {clip["id"]}')
        rows = {}
        for side, candidates in clip['candidates'].items():
            approved = decisions[clip['id']][side]
            by_offset = {c['offset']:c for c in candidates}
            items = []
            for key, pixels in approved.items():
                option = by_offset[int(key)]
                center = marked_center(pixels,option)
                items.append({'family':clip['family'],'position':clip['task'],'holder':side,'take':clip['id'],
                              'offset':option['offset'],'frame':option['frame'],'center_px':center,
                              'graph_cell':cell(center,(1920,1080))})
            selected = next(r for r in items if r['offset']==0)
            rows[side] = (selected,[r for r in items if r['offset']])
        first,second = (rows[clip[k]][0] for k in ('before','after'))
        role_vector = displacement(first['center_px'],second['center_px'])
        role_distance = hypot(*role_vector)
        proposals = []
        for anchor,opposite in [(first,second),(second,first)]:
            side = anchor['holder']
            eligible = []
            for motion in rows[side][1]:
                a,b = (motion,anchor) if anchor==first else (anchor,motion)
                vector = displacement(a['center_px'],b['center_px'])
                difference = abs(hypot(*vector)-role_distance)
                angle = cosine(vector,role_vector)
                same_cell = anchor['graph_cell']==opposite['graph_cell']==motion['graph_cell']
                good = difference<=max(16.,.25*role_distance)
                strict = bool(good and same_cell and role_distance<=PRIMARY_LIMIT and angle>=MIN_DIRECTION_COS)
                data = {'side':side,'offset':motion['offset'],'frame':motion['frame'],'center_px':motion['center_px'],
                        'motion_vector_px':vector,'cosine':angle,'distance_error_px':difference,
                        'all_same_cell':same_cell,'matched_magnitude':good,'strict':strict}
                proposals.append(data)
                if good:
                    eligible.append((not strict,difference,-angle,motion['offset'],motion,data))
            if eligible:
                *_,motion,data = min(eligible)
                controls.append(motion)
                pairs.append({'id':clip['id'],'anchor':anchor,'opposite':opposite,'same':motion,
                              'strict':data['strict'],'geometry':data})
        geometry.append({'take':clip['id'],'role_vector_px':role_vector,'role_distance_px':role_distance,
                         'source_cells':[first['graph_cell'],second['graph_cell']],
                         'candidate_controls':proposals})
        anchors.extend((first,second))
        for row in [first,second,*[m for m in controls if m['take']==clip['id']]]:
            raw = frame_at(clip['source'],row['frame'])
            if raw.shape!=(1080,1920,3):
                raise ValueError('Scope requires original 1920 by 1080 RGB frames')
            path = extracted/f'{clip["id"]}_{row["frame"]}.png'
            Image.fromarray(raw).save(path)
            with Image.open(path) as saved:
                if not np.array_equal(np.asarray(saved),raw):
                    raise ValueError('Lossless full-viewport export failed')
            graph = graph_for(row['holder'],row['graph_cell'],'cardboard box')
            row.update(path=str(path),sha256=image_sha256(path),motion=row['offset']!=0,
                       graph=canonical_graph_json(graph),source_sha256=clip['source_sha256'])
    rows = anchors+controls
    if len({r['sha256'] for r in rows})!=len(rows):
        raise ValueError('Duplicate scored RGB pixels')
    atomic_json(OUT/'scored_manifest.json',{'frames':rows,'comparisons':pairs,'geometry':geometry,
        'precommit_sha256':image_sha256(protocol_file),'review_sha256':image_sha256(review)})
    return rows,pairs


def run():
    rows,pairs = load_locked()
    targets,choice,proofs = extract(rows,OUT/'progress.json',QUESTION)
    targets['native_fixed_cell'] = targets['native_full'][:,0:1,SITE[0]*GRID+SITE[1],:]
    torch.save({'image_sha256':[r['sha256'] for r in rows],**targets},OUT/'targets.pt')
    panels = {}
    for name,subset in [('displacement_matched',pairs),('strict',[c for c in pairs if c['strict']])]:
        if not subset:
            panels[name] = {'directions':0,'families':0}
            continue
        count = len({r['anchor']['family'] for r in subset})
        panels[name] = {'directions':len(subset),'families':count,'activation_geometry':score(rows,subset,targets),
                        'graph_reward':score_reward(rows,subset,{k:targets[k] for k in (
                            'native_full','contextual_prefill','native_fixed_cell')})}
    atomic_json(OUT/'result.json',{'unique_frames':len(rows),'panels':panels,'model_holder_choice':ci(choice,'correct'),
                                  'choice_records':choice,'exact_visual_cache_checks':proofs})
    atomic_json(OUT/'progress.json',{'scoring_complete':True,'frames':len(rows)})


def run_refinement():
    directory = OUT/'grip_boundaries'
    destination = directory/'refined_result'
    destination.mkdir(exist_ok=False)
    manifest = directory/'unshelving_P25_full_box.json'
    lock = directory/'refined_lock.json'
    source = json.loads(manifest.read_text())
    reviewed = json.loads(lock.read_text())
    clip = next(c for c in json.loads((OUT/'precommit.json').read_text())['clips'] if c['id']==reviewed['take'])
    if (source['source_sha256']!=clip['source_sha256'] or image_sha256(Path(clip['source']))!=source['source_sha256']
            or image_sha256(directory/'unshelving_P25_full_box.jpg')!=source['sha256']):
        raise ValueError('Changed RGB clip or fine grip review')
    candidates = {r['frame']:r for r in source['marks']}
    refined = []
    for r in reviewed['records']:
        center = marked_center(r['sheet_xy'],candidates[r['frame']],crop=source['crop'],tile=source['size'])
        location = cell(center,(1920,1080))
        rgb = frame_at(clip['source'],r['frame'])
        path = destination/f'{r["frame"]}.png'
        Image.fromarray(rgb).save(path)
        with Image.open(path) as saved:
            if rgb.shape!=(1080,1920,3) or not np.array_equal(np.asarray(saved),rgb):
                raise ValueError('Fine-review frame must be the exact unmodified full camera frame')
        refined.append(r | {'family':clip['family'],'position':'unshelving_refined', 'center_px':center,'graph_cell':location,
            'graph':canonical_graph_json(graph_for(r['holder'],location,'cardboard box')),
            'path':str(path),'sha256':image_sha256(path)})
    anchor,other,motion = refined
    move = displacement(anchor['center_px'],other['center_px'])
    control = displacement(motion['center_px'],anchor['center_px'])
    shift,control_shift = hypot(*move),hypot(*control)
    error = abs(shift-control_shift)
    angle = cosine(move,control)
    if (not anchor['graph_cell']==other['graph_cell']==motion['graph_cell'] or anchor['graph']!=motion['graph']
            or shift>PRIMARY_LIMIT or error>max(16.,.25*shift) or angle<MIN_DIRECTION_COS
            or not motion['frame']<anchor['frame']<other['frame']):
        raise ValueError(f'Fine review did not pass unchanged strict geometry limits: {shift}, {error}, {angle}')
    pair = {'id':clip['id']+'_refined','anchor':anchor,'opposite':other,'same':motion}
    geometry = {'role_vector_px':move,'motion_vector_px':control,'role_distance_px':shift,
                'motion_distance_px':control_shift,'distance_error_px':error,'cosine':angle}
    atomic_json(destination/'scored_manifest.json',{'comparison':pair,'geometry':geometry,
        'review_sha256':image_sha256(lock),'sheet_manifest_sha256':image_sha256(manifest)})
    original = json.loads((OUT/'scored_manifest.json').read_text())['frames']
    targets = torch.load(OUT/'targets.pt',map_location='cpu',weights_only=True)
    if targets.pop('image_sha256')!=[r['sha256'] for r in original]:
        raise ValueError('The cached activation order differs from the original RGB frame manifest')
    keep = [i for i,r in enumerate(original) if not r['motion'] and r['family']!=clip['family']]
    rows = [original[i] for i in keep]+refined
    current,choices,proofs = extract(refined,destination/'progress.json',QUESTION)
    current['native_fixed_cell'] = current['native_full'][:,0:1,SITE[0]*GRID+SITE[1],:]
    torch.save({'image_sha256':[r['sha256'] for r in refined],**current},destination/'targets.pt')
    combined = {name:torch.cat((targets[name][keep],value)) for name,value in current.items()}
    activation = score(rows,[pair],combined)
    reward = score_reward(rows,[pair],{name:combined[name] for name in ('native_full','contextual_prefill','native_fixed_cell')})
    atomic_json(destination/'result.json',{'scope':'One family. Graph fits exclude it entirely. A geometry-feasible '
        'follow-up can demonstrate a failure or feasibility on these frames. It supplies no population uncertainty.',
        'geometry':geometry,'choice_records':choices,'exact_visual_cache_checks':proofs,
        'activation_geometry':activation,'graph_reward':reward})


@torch.inference_mode()
def run_query_target():
    out = OUT/'role_queried_target'
    out.mkdir(exist_ok=False)
    main_path = OUT/'scored_manifest.json'
    refined_path = OUT/'grip_boundaries/refined_result/scored_manifest.json'
    main = json.loads(main_path.read_text())
    refinement = json.loads(refined_path.read_text())['comparison']
    examples = [refinement[k] for k in ('anchor','opposite','same')]
    held_family = examples[0]['family']
    original = main['frames']
    refined_panel = [r for r in original if not r['motion'] and r['family']!=held_family]+examples
    unique = {r['sha256']:r for r in original+examples}
    spec = NativeFeatureContract()
    atomic_json(out/'protocol.json',{'fixed_prompt':QUERY_TARGET,'contract':spec.fingerprint(),
        'manifests':{str(p):image_sha256(p) for p in (main_path,refined_path)},
        'scope':'One complete final prefill activation (2,560 native outputs) for a fixed question and unmodified '
                'RGB. The question is identical for all photos. All loss scores reconstruct this same vector '
                'from the canonical graph. This prompted diagnostic is separate from the unchanged full '
                'visual tensor and the prior natural-image scale gate. No role label enters the encoder or '
                'the query. No held participant activation is used to fit any of its reconstructions.'})
    settings = json.loads(SETTINGS.read_text())
    qwen = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                        local_model_path=settings['local_model_path'])
    vectors, proofs = {},[]
    for i,(digest,row) in enumerate(unique.items()):
        photo = Path(row['path'])
        if image_sha256(photo)!=digest:
            raise ValueError('A locked image differs before question prefill')
        record = extract_native_features(qwen,photo,spec)
        vector = final_prefill(qwen,record,QUERY_TARGET)
        if i in (0,len(unique)//2,len(unique)-1):
            proofs.append(verify_pixels(qwen,record,photo,spec,QUERY_TARGET))
        vectors[digest] = vector
    torch.save({'sha256':list(vectors),'activations':torch.stack(list(vectors.values()))},out/'targets.pt')
    panels = {}
    for name,rows,pairs in [('displacement_matched',original,main['comparisons']),('strict_refined',refined_panel,[refinement])]:
        targets = {'role_queried_prefill':torch.stack([vectors[r['sha256']] for r in rows])[:,None,:]}
        panels[name] = {'activation_geometry':score(rows,pairs,targets),'graph_reward':score_reward(rows,pairs,targets)}
    atomic_json(out/'result.json',{'unique_frames':len(unique),'exact_visual_cache_checks':proofs,'panels':panels})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

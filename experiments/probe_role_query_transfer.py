"""Compare a fixed object-agnostic role query across two physical handover datasets."""
import json
from pathlib import Path

import torch

from experiments.probe_contextual_role_target import PROMPT, final_prefill, verify_pixels
from experiments.probe_genoa_motion_control import OUT as GENOA, PANELS, score_reward
from experiments.probe_phase_matched_handover import ci
from experiments.probe_sequential_same_take import OUT as CORNELL
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_features import NativeFeatureContract, extract_native_features


OUT = CORNELL/'cross_lab_role_query'
ROLE_QUERY = 'Which person is visibly holding the object being handed over? Answer using only the word left or right.'
PROMPTS = {'role_query':ROLE_QUERY,'scene_prompt':PROMPT}


def panels():
    cornell_path = CORNELL/'scored_manifest.json'
    fine_path = CORNELL/'grip_boundaries/refined_result/scored_manifest.json'
    genoa_path = GENOA/'scored_manifest.json'
    source_paths = [cornell_path,fine_path,genoa_path]
    cornell = json.loads(cornell_path.read_text())
    genoa = json.loads(genoa_path.read_text())['comparisons']
    fine = json.loads(fine_path.read_text())['comparison']
    anchors = []
    for panel in PANELS.values():
        source = panel/'protocol.json'
        source_paths.append(source)
        frozen = json.loads(source.read_text())
        near = set(map(tuple,frozen['near_location_keys']))
        anchors.extend(r for r in frozen['rows'] if (r['family'],r['position']) in near)
    return {'cornell':[r for r in cornell['frames'] if not r['motion']],'genoa':anchors}, {
        'cornell':cornell['comparisons'],'genoa':genoa,'cornell_strict':[fine]},source_paths


def score_external(donors, pairs, bank):
    folds, images, trials = [],[],[]
    for family in sorted({r['anchor']['family'] for r in pairs}):
        relevant = [r for r in pairs if r['anchor']['family']==family]
        holdout = {row['sha256']:row for r in relevant for row in (r['anchor'],r['opposite'],r['same'])}
        if (any(r['family']==family for r in donors) or set(holdout)&{r['sha256'] for r in donors}
                or any(r['family']!=family for r in holdout.values())):
            raise ValueError('Cross-lab fit and test families or image bytes overlap')
        rows = donors+sorted(holdout.values(),key=lambda row:row.get('motion',False))
        targets = torch.stack([bank[r['sha256']] for r in rows])
        if targets.ndim==2:
            targets = targets[:,None,:]
        fold = score_reward(rows,relevant,{'prefill':targets})['prefill']
        folds.extend(fold['fits'])
        images.extend(fold['image_scores'])
        trials.extend(fold['trial_scores'])
    return {'fve':ci(images,'fve_numerator','baseline'),'vs_blind':ci(images,'vs_blind','baseline'),
            'accuracy':ci(images,'correct'),'role_exceeds_motion':ci(trials,'role_exceeds_motion'),
            'role_minus_motion':ci(trials,'role_minus_motion'),'fits':folds,'image_scores':images,'trial_scores':trials}


def score_within_lab(anchors, pairs, bank):
    context = {row['sha256']:row for row in anchors}
    context.update({case['same']['sha256']:case['same'] for case in pairs})
    rows = list(context.values())
    targets = torch.stack([bank[row['sha256']] for row in rows])[:,None,:]
    return score_reward(rows,pairs,{'prefill':targets})['prefill']


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=False)
    fit,comparison,source_paths = panels()
    records = [r for donors in fit.values() for r in donors]
    records.extend(row for comparisons in comparison.values() for case in comparisons
                   for row in (case['anchor'],case['opposite'],case['same']))
    unique = {r['sha256']:r for r in records}
    spec = NativeFeatureContract()
    proto = {'contract':spec.fingerprint(),'prompts':PROMPTS,'target':'complete final 2560-dimensional prefill vector',
             'source_sha256':{str(p):image_sha256(p) for p in source_paths},
             'donor_groups':{k:sorted({r['family'] for r in rows}) for k,rows in fit.items()},
             'scored_frame_sha256':list(unique),
             'scope':'Questions are fixed across datasets and contain no object category, graph, target person or '
                     'image-specific information. The original scene-prompt target uses the identical pixels and '
                     'decoder method. Fit amplitudes, location baseline and actor correction only on the opposite '
                     'lab; exclude all held-lab activations from fits. Cornell-strict is a one-family check.'}
    atomic_json(OUT/'protocol.json',proto)
    settings = json.loads(SETTINGS.read_text())
    controller = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                               local_model_path=settings['local_model_path'])
    bank = {k:{} for k in PROMPTS}
    proofs = []
    for i,(digest,row) in enumerate(unique.items()):
        path = Path(row['path'])
        if image_sha256(path)!=digest:
            raise ValueError('Locked original RGB changed before transfer extraction')
        record = extract_native_features(controller,path,spec)
        for name,prompt in PROMPTS.items():
            bank[name][digest] = final_prefill(controller,record,prompt)
            if i in {0,len(unique)//2,len(unique)-1}:
                proofs.append({'prompt':name,**verify_pixels(controller,record,path,spec,prompt)})
        if i%8==0 or i+1==len(unique):
            atomic_json(OUT/'state.json',{'stage':'extracting','done':i+1,'total':len(unique)})
    torch.save({'sha256':list(unique),**{k:torch.stack(list(v.values())) for k,v in bank.items()}},OUT/'targets.pt')
    output = {}
    for name,to,donors in [('cornell_to_genoa','genoa','cornell'),('genoa_to_cornell','cornell','genoa'),
                           ('genoa_to_cornell_strict','cornell_strict','genoa')]:
        output[name] = {k:score_external(fit[donors],comparison[to],v) for k,v in bank.items()}
    within = {lab:{k:score_within_lab(fit[lab],comparison[lab],v) for k,v in bank.items()}
              for lab in ('cornell','genoa')}
    atomic_json(OUT/'result.json',{'protocol_sha256':image_sha256(OUT/'protocol.json'),'full_rgb_frames':len(unique),
                                  'exact_cache_proofs':proofs,'transfer':output,'within_lab':within})
    atomic_json(OUT/'state.json',{'stage':'completed','frames':len(unique)})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

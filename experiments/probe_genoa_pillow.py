"""Test actor-sensitive reconstruction on larger Genoa handover items."""
import json
import time

import torch

from experiments.probe_genoa_handover import QUESTION, ci, compare_targets, extract, load_rows, paired_geometry
from experiments.review_genoa_pillow import CONFIGURATIONS, ITEM, OUTPUT
from graphbind.image_data import atomic_json
from graphbind.relational_features import NativeFeatureContract

ANALYSIS = OUTPUT/'analysis'


def run() -> dict:
    ANALYSIS.mkdir(exist_ok=False)
    started = time.monotonic()
    lock,rows = load_rows(OUTPUT,ANALYSIS,item=ITEM,configurations=CONFIGURATIONS)
    geometry = paired_geometry(rows,lock['near_displacement_threshold_px'])
    near = {(r['family'],r['phase']) for r in geometry if r['near'] and r['same_location']}
    native_contract = NativeFeatureContract().fingerprint()
    atomic_json(ANALYSIS/'protocol.json',{'item':ITEM,'unchanged_full_contract':native_contract,
                                         'near_location_keys':sorted(near),'geometry':geometry,'rows':rows})
    question = QUESTION.replace('green mug',ITEM)
    targets,choices,proofs = extract(rows,ANALYSIS/'state.json',question=question)
    atomic_json(ANALYSIS/'raw_prefill_proof.json',proofs)
    atomic_json(ANALYSIS/'actor_choices.json',{'question':question,'summary':ci(choices,'correct'),'records':choices})
    torch.save({'image_sha256':[r['sha256'] for r in rows],**targets},ANALYSIS/'targets.pt')
    result = {'records':len(rows),'participant_pairs':len({r['family'] for r in rows}),'near_pairs':len(near),
              'geometry':geometry,'actor_choices':ci(choices,'correct'),'scores':compare_targets(rows,targets,near),
              'seconds':time.monotonic()-started}
    atomic_json(ANALYSIS/'result.json',result)
    atomic_json(ANALYSIS/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({name:{'ordering':score['activation_ordering']['pooled_ordering'],
                            'over_actor_blind':score['all_frames_reconstruction']['absolute_vs_blind'],
                            'paired_fve':score['all_frames_reconstruction']['contrast_fve']}
                      for name,score in result['scores'].items()},indent=2))

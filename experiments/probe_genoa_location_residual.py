"""Compare raw and location-residualized actor fits on the same held Genoa pixels."""
import json
from pathlib import Path

import torch

from experiments.probe_genoa_handover import OUT as MUG
from experiments.probe_genoa_pillow import ANALYSIS as PILLOW
from experiments.probe_phase_matched_residual import compare
from graphbind.image_data import atomic_json

DESTINATION = MUG.parent/'location_residual'
TARGETS = ('native_full','contextual_prefill','coarse_rgb','item_center_geometry')


def load(panel: Path) -> tuple[list[dict],dict[str,torch.Tensor],set[tuple[str,str]],dict]:
    protocol = json.loads((panel/'protocol.json').read_text())
    result = json.loads((panel/'result.json').read_text())
    vectors = torch.load(panel/'targets.pt',weights_only=True,map_location='cpu')
    rows = protocol['rows']
    if vectors['image_sha256']!=[row['sha256'] for row in rows]:
        raise ValueError(f'The target bank is detached from the locked photos in {panel}')
    return rows,{name:vectors[name] for name in TARGETS},{tuple(key) for key in protocol['near_location_keys']},result


def same_baseline(first: dict, second: dict) -> None:
    for a,b in zip(first['absolute_errors'],second['absolute_errors'],strict=True):
        fields = ('family','position','holder')
        if (any(a[name]!=b[name] for name in fields) or abs(a['errors']['blind']-b['errors']['blind'])>1e-9
                or abs(a['baseline']-b['baseline'])>1e-9):
            raise ValueError('The actor correction changed a held baseline or one of the scored rows')


def fit(rows, vectors, near, prior=None):
    subsets = {'all_frames':list(range(len(rows))),'near':[
        i for i,row in enumerate(rows) if (row['family'],row['position']) in near]}
    out = {}
    for name,target in vectors.items():
        out[name] = {}
        for subset,idx in subsets.items():
            observed = [rows[i] for i in idx]
            if len({r['family'] for r in observed})<4:
                continue
            raw = compare(observed,target[idx])
            if prior is not None:
                key = 'all_frames_reconstruction' if subset=='all_frames' else 'near_refit_reconstruction'
                saved = prior['scores'][name][key]
                same_baseline(raw,saved)
                if abs(saved['absolute_vs_blind']['estimate']-raw['absolute_vs_blind']['estimate'])>1e-9:
                    raise ValueError('The ordinary actor estimator failed to reproduce the prior experiment')
            residual = compare(observed,target[idx],residualize_location=True)
            same_baseline(raw,residual)
            out[name][subset] = {'raw_direction':raw,'location_residual_direction':residual}
    return out


def run() -> dict:
    DESTINATION.mkdir(exist_ok=False)
    panels = {name:load(path) for name,path in (('mug',MUG),('pillow',PILLOW))}
    separate = {name:fit(*panel) for name,panel in panels.items()}
    rows = [r | {'position':f'{name}:{r["position"]}'} for name,panel in panels.items() for r in panel[0]]
    if len({r['sha256'] for r in rows})!=len(rows):
        raise ValueError('Combined panel must keep each original frame exactly once')
    near = {(family,f'{name}:{phase}') for name,panel in panels.items() for family,phase in panel[2]}
    vectors = {name:torch.cat([panel[1][name] for panel in panels.values()]) for name in TARGETS}
    result = {'scope':'Keep the exact actor-blind graph model and sample set. Learn the shared actor direction '
                      'from target changes after subtracting strictly out-of-family blind predictions. Nested '
                      'participant folds select a nonnegative amplitude. A combined fold holds out both items '
                      'for all frames of a participant pair. Only the canonical graph determines test predictions.',
              'panels':separate | {'combined':fit(rows,vectors,near)}}
    atomic_json(DESTINATION/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({panel:{name:{subset:mode['location_residual_direction']['absolute_vs_blind']
                                   for subset,mode in subsets.items()} for name,subsets in targets.items()}
                      for panel,targets in result['panels'].items()},indent=2))

"""Score fresh reviewed cross-assignments with the first panel's fixed fitting data."""
import json
from pathlib import Path

import torch

from experiments.prepare_crossed_natural_roles import OUT as FIRST
from experiments.prepare_hard_crossed_roles import OUT
from experiments.probe_crossed_natural_roles import geometry_control, locked, scores_for
from experiments.probe_role_factor_support import build
from experiments.probe_scoped_role_readout import normalized_targets
from experiments.probe_vision_encoder_capacity import SPEC
from experiments.probe_vision_encoder_transfer import collect
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract, configure_reset_prompt, extract_native_features


@torch.inference_mode()
def collect_qwen(panel,destination):
    spec = NativeFeatureContract()
    settings = json.loads(SETTINGS.read_text())
    qwen = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                        local_model_path=settings['local_model_path'])
    configure_reset_prompt(qwen)
    records = {}
    for r in panel.transfer:
        digest = r['provenance']['image_sha256']
        native = extract_native_features(qwen,Path(r['registered_pixels']),spec)
        if native.image_sha256!=digest:
            raise ValueError('Fresh pixels differ from the source registry')
        records[digest] = native
    torch.save({'sha256':list(records),'levels':torch.stack([r.levels for r in records.values()]),
                'native_contract':spec.fingerprint()},destination/'held_qwen_levels.pt')
    return records


def verify_fit(old,new):
    if old['anchor_ridge']!=new['anchor_ridge']:
        raise ValueError('The held panel changed the location fit')
    for branch in ('location','unbound_interaction','interaction'):
        a,b = old['scopes'][branch],new['scopes'][branch]
        if (a['alpha'],a['residual_amplitude'])!=(b['alpha'],b['residual_amplitude']):
            raise ValueError('The held panel changed tuned training parameters')
        mismatch = max(abs(i['mse_sum']-j['mse_sum']) for i,j in zip(a['train_cv'],b['train_cv'],strict=True))
        if mismatch>1e-6:
            raise ValueError(f'Fit-only CV changed by {mismatch}')


def run():
    panel,accepted,protocol = locked(OUT)
    original_path = FIRST/'scored/result.json'
    original = json.loads(original_path.read_text())['scores']
    destination = OUT/'scored'
    destination.mkdir(exist_ok=False)
    kernels,projections = build(panel)
    geometry,_ = geometry_control(panel.train,accepted)
    atomic_json(destination/'precommit.json',{'source_sha256':image_sha256(OUT/'protocol.json'),
        'visual_sha256':image_sha256(OUT/'visual_decisions.json'),'fit_result_sha256':image_sha256(original_path),
        'fit':len(panel.train),'held_ids':[r['row']['id'] for r in accepted],'foil_support':projections,
        'scope':'Only held targets and graph rows are new. Reuse the original training activations and graph factors. '
                'Require identical training-only ridge and amplitude choices and numerical agreement of fit CV.'})
    held_native = collect_qwen(panel,destination)
    torch.cuda.empty_cache()

    def read(row,source,contract):
        digest = row['provenance']['image_sha256']
        if digest in held_native:
            return held_native[digest]
        return feature_for(row,source,contract)

    data,_ = normalized_targets(panel.rows,len(panel.train),read_features=read)
    results = {}
    for name,values in data.items():
        results[name] = scores_for(values,panel,kernels,geometry)
        verify_fit(original[name],results[name])
    del data

    key = 'dinov3_7b_all_patches'
    dino = destination/'dinov3_7b'
    dino.mkdir()
    previous = torch.load(FIRST/'scored/dinov3_7b/patch_targets.pt',map_location='cpu',weights_only=True,mmap=True)
    index = {digest:i for i,digest in enumerate(previous['sha256'])}
    registry = {r['provenance']['image_sha256']:Path(r['registered_pixels']) for r in panel.transfer}
    fresh = collect(SPEC,registry,dino)
    fit = [previous['targets'][index[r['provenance']['image_sha256']]] for r in panel.train]
    values = torch.stack(fit+list(fresh.values())).float().flatten(1)
    del previous,fresh,fit
    count = len(panel.train)
    values -= values[:count].mean(0)
    values /= values[:count].square().mean().sqrt().clamp_min(1e-9)
    results[key] = scores_for(values,panel,kernels,geometry)
    verify_fit(original[key],results[key])
    atomic_json(destination/'result.json',{'fit':count,'candidates':len(protocol['review']),
        'reviewed':len(accepted),'fit_replay_pass':True,'scores':results})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

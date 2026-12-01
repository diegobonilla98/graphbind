"""Compare same-activation graph reconstruction across frozen vision encoders."""
import json
from pathlib import Path
import time

from PIL import Image, ImageOps
import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_scoped_role_readout import GRID, SITE
from experiments.probe_contextual_role_replication import locked_panel
from experiments.probe_contextual_role_target import graph_inputs, panels
from experiments.probe_scoped_role_readout import scoped_kernels
from experiments.probe_scoped_role_residual import compare
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_evaluation import family_interval


OUT = OUTPUT/'vision_encoder_transfer'
SIDE = 384
PATCH = 16
PATCH_GRID = SIDE//PATCH
FIXED_PATCH = tuple((v*PATCH_GRID+PATCH_GRID//2)//GRID for v in SITE)
BATCH = 12
MODELS = {
    'dinov3_small': ('facebook/dinov3-vits16-pretrain-lvd1689m','114c1379950215c8b35dfcd4e90a5c251dde0d32',384),
    'siglip2_so400m': ('google/siglip2-so400m-patch16-384','dd658faac399427308559e2c3ac1e99cbe43845d',1152),
}
BRANCHES = ('location','unbound_interaction','interaction')


def source_row(panel, row):
    if 'registered_pixels' in row:
        return Path(row['registered_pixels'])
    if panel.paired:
        return Path(row['image_path'])
    return SOURCE/'pixels'/Path(row['image_path']).name


def pixels(path, digest):
    if image_sha256(path)!=digest:
        raise ValueError(f'Frozen encoder input differs from the registered pixels: {path}')
    with Image.open(path) as img:
        return ImageOps.pad(img.convert('RGB'),(SIDE,SIDE),method=Image.Resampling.BICUBIC,color=(127,127,127))


def load_encoder(spec):
    from transformers import AutoImageProcessor, AutoModel

    model_id,revision,width = spec
    model,report = AutoModel.from_pretrained(model_id,revision=revision,local_files_only=True,
                                            dtype=torch.bfloat16,output_loading_info=True)
    if any(report.values()):
        raise ValueError(f'Frozen encoder weight restoration failed for {model_id}: {report}')
    processor = AutoImageProcessor.from_pretrained(model_id,revision=revision,local_files_only=True)
    if model.config.model_type=='siglip':
        model = model.vision_model
        skip = 0
    else:
        skip = 1+int(model.config.num_register_tokens)
    return model.to('cuda').eval().requires_grad_(False),processor,skip,width


@torch.inference_mode()
def encode(model, processor, skip, width, views):
    batch = processor(images=views,do_resize=False,return_tensors='pt')
    if set(batch)!={'pixel_values'} or batch['pixel_values'].shape!=(len(views),3,SIDE,SIDE):
        raise ValueError('Processor did not preserve the locked image viewport')
    y = model(**batch.to(device='cuda',dtype=torch.bfloat16),return_dict=True).last_hidden_state
    spatial = y[:,skip:].contiguous().cpu()
    if spatial.shape!=(len(views),PATCH_GRID**2,width) or not torch.isfinite(spatial).all():
        raise ValueError(f'Unexpected frozen patch tensor {tuple(spatial.shape)}')
    return spatial


def collect(spec, registry, destination):
    model,processor,skip,width = load_encoder(spec)
    cache = {}
    ordered = list(registry.items())
    proof = []
    for i in range(0,len(ordered),BATCH):
        entries = ordered[i:i+BATCH]
        batch = [pixels(path,digest) for digest,path in entries]
        data = encode(model,processor,skip,width,batch)
        if i in {0,(len(ordered)//(2*BATCH))*BATCH}:
            repeated = encode(model,processor,skip,width,batch)
            if not torch.equal(data,repeated):
                raise ValueError('Identical frozen encoder inputs produce different cached tensor bytes')
            proof.append({'first_sha256':entries[0][0],'batch':len(entries),'exact':True})
        cache.update((digest,array) for (digest,_),array in zip(entries,data,strict=True))
        atomic_json(destination/'state.json',{'stage':'extracting','done':len(cache),'total':len(ordered)})
    path = destination/'patch_targets.pt'
    torch.save({'sha256':list(cache),'targets':torch.stack(list(cache.values()))},path)
    atomic_json(destination/'extraction.json',{'shape':[len(cache),PATCH_GRID**2,width],
        'register_or_class_tokens_removed':skip,'repeat_checks':proof,'cache_sha256':image_sha256(path)})
    return cache


def evaluate(panel, dense, protocol, kernels):
    count = len(panel.train)
    row,col = FIXED_PATCH
    truth = [{'predicate':p} for p in panel.predicates]
    raw = dense.float()
    modes = {'all_patches':raw.flatten(1),'fixed_patch':raw[:,row*PATCH_GRID+col],'mean_patch':raw.mean(1)}
    stats = {}
    for name,values in modes.items():
        y = values-values[:count].mean(0)
        y /= y[:count].square().mean().sqrt().clamp_min(1e-9)
        values = compare(y,panel.rows,truth,kernels,count,len(panel.transfer),branches=BRANCHES,
                         role_positions=panel.role_positions)
        gain_rows = [r | {'gain':r['unbound_interaction_error']-r['interaction_error']} for r in values['records']]
        gain = family_interval(gain_rows,'gain','baseline',SEED,10000)
        interaction = values['scopes']['interaction']
        limits = protocol['gates']
        delta = interaction['vs_frozen_location']
        accuracy = interaction['role_accuracy']
        values['bound_minus_unbound'] = gain
        values['readiness_pass'] = all((interaction['fve']>0,delta['estimate']>=limits['fve_gain_over_location_at_least'],
            delta['ci95'][0]>0,gain['ci95'][0]>0,accuracy['estimate']>=limits['reviewed_accuracy_at_least'],
            accuracy['ci95'][0]>limits['reviewed_accuracy_lower_limit_above']))
        stats[name] = values
    return stats


def run():
    OUT.mkdir(exist_ok=False)
    start = time.monotonic()
    existing = {p.name:p for p in panels()}
    replication,protocol = locked_panel()
    cohorts = [existing['controlled'],existing['corroborated_psg'],replication]
    kernel_banks = {}
    panel_receipts = {}
    registry = {}
    for panel in cohorts:
        graphs,foils = graph_inputs(panel)
        kernel_banks[panel.name] = scoped_kernels(graphs,foils,len(panel.train),scopes=BRANCHES)
        for row in panel.rows:
            registry.setdefault(row['provenance']['image_sha256'],source_row(panel,row))
        panel_receipts[panel.name] = {'manifest_sha256':image_sha256(panel.manifest),
            'train_ids':[r['id'] for r in panel.train], 'transfer_ids':[r['id'] for r in panel.transfer],
            'review_ids':[r['id'] for r in panel.review],
            'source_sha256':[r['provenance']['image_sha256'] for r in panel.rows]}
    atomic_json(OUT/'protocol.json',{'models':MODELS,'image_view':[SIDE,SIDE],'patch_grid':[PATCH_GRID,PATCH_GRID],
        'fixed_patch':FIXED_PATCH,'feature_dtype':'bfloat16','panels':panel_receipts,'gates':protocol['gates'],
        'scope':'Same frozen pixel view, original locked family panels and common graph-only location and interaction '
                'readout. No trained encoder, pixel or pose inputs to the graph decoder. Full final layer patches are '
                'the primary target for each alternate encoder. One fixed patch and the patch mean are secondary. '
                'The natural panels previously served Qwen tests and are held out from these fits.'})
    results = {}
    for key,spec in MODELS.items():
        destination = OUT/key
        destination.mkdir()
        cache = collect(spec,registry,destination)
        torch.cuda.empty_cache()
        scores = {}
        for panel in cohorts:
            atomic_json(destination/'state.json',{'stage':'scoring','panel':panel.name})
            dense = torch.stack([cache[r['provenance']['image_sha256']] for r in panel.rows])
            scores[panel.name] = evaluate(panel,dense,protocol,kernel_banks[panel.name])
            atomic_json(destination/f'{panel.name}.json',scores[panel.name])
        results[key] = scores
        atomic_json(destination/'state.json',{'stage':'completed'})
    atomic_json(OUT/'result.json',{'targets':results,'seconds':time.monotonic()-start})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()

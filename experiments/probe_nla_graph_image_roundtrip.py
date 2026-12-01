"""Test a frozen graph-to-image-to-activation path with matched diffusion noise."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from PIL import Image, ImageDraw, ImageOps
import torch

from experiments.fit_nla_binding_residual import evaluate, score_pass
from experiments.probe_nla_spatial import read
from experiments.prepare_scoped_role_readout import LOCATION, REGIONS
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_features import NativeFeatureContract, extract_native_features

AVAILABLE = Path.home()/'.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0'
ARMS = ('graph', 'bag', 'foil', 'without_test_edges')
SEEDS = (1907,)
SIZE = 1024
STEPS = 25


def prompt(code):
    graph = json.loads(code)
    nodes = {n['id']:n for n in graph['nodes']}
    people = [n for n in graph['nodes'] if n['label']=='person']
    objects = [n for n in graph['nodes'] if n['label'] not in {*REGIONS,'person'}]
    if len(people)!=2 or len(objects)!=1 or any(not n['attributes'] for n in people):
        raise ValueError('This pilot uses the existing two-person, one-item graph scope')
    name = {n['id']: 'person with '+', '.join(n['attributes']) for n in people}
    name[objects[0]['id']] = objects[0]['label']
    parts = ['A candid photograph of two people.',
             'One '+name[people[0]['id']]+', one '+name[people[1]['id']]+'.',
             'A '+name[objects[0]['id']]+'.']
    for edge in sorted(graph['edges'],key=lambda e:e['predicate']==LOCATION):
        if edge['predicate']=='holding':
            parts.append(f"The {name[edge['source']]} is holding the {name[edge['target']]}.")
        elif edge['predicate']==LOCATION:
            region = nodes[edge['target']]['label'].replace(' third of image','')
            parts.append(f"The {name[edge['source']]} is at {region}.")
        else:
            raise ValueError('Unexpected relation in the archived graph scope')
    return ' '.join(parts)


def contact_sheet(rows, originals, out):
    labels = ('Original', 'Correct binding', 'No edges', 'Wrong binding', 'Test edge removed')
    width, height = 190, 150
    sheet = Image.new('RGB',(len(labels)*width,(height+18)*len(rows)+26),'white')
    draw = ImageDraw.Draw(sheet)
    for j,label in enumerate(labels):
        draw.text((j*width+6,6),label,fill='black')
    for i,(record,original) in enumerate(zip(rows,originals,strict=True)):
        y = 23+i*(height+18)
        paths = [original] + [out/'images'/f'{record["id"].replace(":","_")}_{arm}_{SEEDS[0]}.png' for arm in ARMS]
        for j,path in enumerate(paths):
            with Image.open(path) as image:
                sample = ImageOps.contain(image.convert('RGB'),(width-6,height-4))
                sheet.paste(sample, (j*width+(width-sample.width)//2,y))
        draw.text((6,y+height-2),record['id'],fill='black')
    sheet.save(out/'preview.jpg',quality=92)


@torch.inference_mode()
def run(cache, instance_protocol, out):
    from diffusers import StableDiffusionXLPipeline

    started = time.monotonic()
    torch.set_num_threads(6)
    out.mkdir(exist_ok=False)
    (out/'images').mkdir()
    shutil.copy2(__file__,out/'source.py')
    source = read(instance_protocol)['panel']
    block = torch.load(cache/'reviewed_instances.pt',weights_only=True,mmap=True,map_location='cpu')
    if [r['id'] for r in source]!=[r['id'] for r in block['records']]:
        raise ValueError('Source and frozen targets differ')
    flags = ('natural_role_support_refit','projected_role_decoder')
    priority = lambda i:hashlib.sha256(('roundtrip-v1:'+source[i]['family']).encode()).hexdigest()
    locs = [i for cohort in flags for i in sorted(
        (j for j,r in enumerate(source) if r['cohort']==cohort),key=priority)[:4]]
    rows = [block['records'][i] for i in locs]
    wires = [block['wires'][i] for i in locs]
    prompts = [{k:prompt(c[k]) for k in ARMS} for c in wires]
    revision = (AVAILABLE/'refs/main').read_text().strip()
    snapshot = AVAILABLE/'snapshots'/revision
    scheduler = read(snapshot/'scheduler/scheduler_config.json')['_class_name']
    atomic_json(out/'protocol.json',{'rows':rows,'prompts':prompts,'image_size':SIZE,'steps':STEPS,'cfg':6.,
        'checkpoint_scheduler':scheduler,
        'snapshot':revision,'seeds':SEEDS,'instance_protocol_sha256':image_sha256(instance_protocol),
        'target_sha256':image_sha256(cache/'reviewed_instances.pt'),
        'selection':'Four examples per archived V-COCO cohort by family hash. Existing reviewed graphs. '
                    'Diffusion receives only graph text and shared seed. No learned or fitted parameters. '
                    'Discard no decoded attempts. Raw fixed native field MSE is primary. '
                    'This eight-family test screens a pretrained rendering route.'})
    pipe = StableDiffusionXLPipeline.from_pretrained(snapshot,dtype=torch.float16,local_files_only=True,
                                                    use_safetensors=True,add_watermarker=False).to('cuda')
    if type(pipe.scheduler).__name__ != scheduler:
        raise ValueError("Pipeline did not retain the checkpoint scheduler")
    pipe.set_progress_bar_config(disable=True)
    for tokenizer in (pipe.tokenizer,pipe.tokenizer_2):
        if any(len(tokenizer(p).input_ids)>tokenizer.model_max_length for row in prompts for p in row.values()):
            raise ValueError('A graph prompt would truncate; shorten representation before any decoding')
    for record, text in zip(rows,prompts,strict=True):
        for seed in SEEDS:
            rng = torch.Generator(device='cuda').manual_seed(seed)
            z = torch.randn((1,4,SIZE//8,SIZE//8), device='cuda',dtype=torch.float16,generator=rng)
            generated = pipe(list(text.values()),latents=z.repeat(len(ARMS),1,1,1),width=SIZE,height=SIZE,
                             num_inference_steps=STEPS,guidance_scale=6.).images
            for arm,img in zip(ARMS,generated,strict=True):
                img.save(out/'images'/f'{record["id"].replace(":","_")}_{arm}_{seed}.png')
        print(record['id'],'rendered',flush=True)
    del pipe
    torch.cuda.empty_cache()
    contract = NativeFeatureContract()
    settings = read(SETTINGS)
    encoder = LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                            local_model_path=settings['local_model_path'])
    by_seed = {seed:{arm:torch.stack([extract_native_features(
        encoder,out/'images'/f'{r["id"].replace(":","_")}_{arm}_{seed}.png',contract).levels[0].float()
        for r in rows]) for arm in ARMS} for seed in SEEDS}
    all_preds = {str(seed):values for seed,values in by_seed.items()}
    torch.save({'frozen_contract':contract.fingerprint(),'predictions':all_preds},out/'activations.pt')
    results = {}
    for treatment,pred in all_preds.items():
        panel = {'pred':pred,'mean':block['mean'],'targets':block['targets'][locs],'records':rows,'wires':wires}
        losses, summary = evaluate(panel,{},0.,1.,precomputed=True)
        results[treatment] = summary | {'pass':bool(score_pass(summary))}
        atomic_json(out/f'{treatment}_losses.json',losses)
    contact_sheet(rows,[source[i]['pixels'] for i in locs],out)
    atomic_json(out/'summary.json',{'results':results,'time_seconds':time.monotonic()-started})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('cache','instance_protocol','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))

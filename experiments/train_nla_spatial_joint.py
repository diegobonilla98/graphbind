"""Sustained natural-image training with a discrete graph and a trainable native spatial readout."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
from pathlib import Path
import shutil
import time

import torch

from experiments.train_nla_natural import CACHE, ROOT, attempt_row
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.nla_graph import Attempt, NativeGraphNLA
from graphbind.nla_native_decoder import DECODER_BANKS, DECODER_PROMPT, NativeSpatialDecoder, spatial_regions
from graphbind.relational_adapters import bank_parameters, copy_adapter
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.relational_optimization import graph_communication_cost, valid_group_advantages
from graphbind.schema import SceneGraph
from graphbind.symbolic_audit import symbolic_alignment

SOURCE = CACHE/'supervised_initialization.pt'
CALIBRATION = ROOT/'runs/nla_spatial_transfer_20261130/calibration.pt'
MODEL_CONFIG = ROOT/'configs/relational_reset.json'


def read(path):
    return json.loads(path.read_text())


def select(settings):
    historical = read(CACHE/'selection.json')['splits']
    reserved = historical['final']
    skip_families = {r['source_group'] for r in reserved}
    skip_images = {r['provenance']['image_sha256'] for r in reserved}
    cached = {p.stem for p in (CACHE/'native_features').glob('*.pt')}
    data = ROOT/'data/pretraining/external_v1'

    def priority(value):
        return hashlib.sha256(f"{settings['seed']}:{value}".encode()).digest()

    result = {}
    n_train=settings['stages'][-1][1]
    n_warm=settings.get('warm_families',0)
    n_val=settings['validation_families']
    for split,n in (('val',n_val+settings.get('confirmation_families',0)),('train',n_train+n_warm)):
        candidates = []
        with (data/f'{split}.jsonl').open() as source:
            for line in source:
                r = json.loads(line)
                if r['provenance']['image_sha256'] in cached:
                    candidates.append(r)
        candidates.sort(key=lambda r:(priority(r['source_group']),priority(r['id'])))
        result[split] = []
        for row in candidates:
            digest = row['provenance']['image_sha256']
            family = row['source_group']
            if family in skip_families or digest in skip_images:
                continue
            if split=='train':
                # Train startup and every batch only need the frozen feature identifier.
                row = {k:row[k] for k in ('id','source_group','provenance')}
            result[split].append(row)
            skip_families.add(family)
            skip_images.add(digest)
            if len(result[split])==n:
                break
        if len(result[split])!=n:
            raise ValueError(f'{split} needs {n} distinct registered cached families')
    if n_warm:
        result['warm']=result['train'][n_train:]
        result['train']=result['train'][:n_train]
    if settings.get('confirmation_families'):
        result['confirmation']=result['val'][n_val:]
        result['val']=result['val'][:n_val]
    return result


def import_protocol(out,context,selected):
    pair_path=ROOT/context['warm_archive']
    pairs=torch.load(pair_path,weights_only=True,map_location='cpu',mmap=True)
    n=pairs['n_train']
    rows=pairs['rows'][:n]
    wanted={r['id']:code for r,code in zip(rows,pairs['messages'][:n],strict=True)}
    receipts={}
    journal=(ROOT/context['protocol_checkpoint']).parent/'samples.jsonl'
    for line in journal.read_text().splitlines():
        for r in json.loads(line)['reference']:
            if r['id'] in wanted and r['message']==wanted[r['id']]:
                receipts.setdefault(r['id'],r)
    held={v['source_group'] for v in selected['val']+selected.get('confirmation',[])}
    if len(receipts)!=len(rows) or any(r['source_group'] in held for r in rows):
        raise ValueError('Archived protocol pairs changed or overlap held validation')
    selected['warm']=rows
    atomic_json(out/'warm_teacher_graphs.json',[receipts[r['id']] for r in rows])


def context_alignment(context):
    pairs=torch.load(ROOT/context['warm_archive'],weights_only=True,map_location='cpu',mmap=True)
    n=pairs['n_train']
    key=str(context['layer'])
    slots=context['slots']
    x=pairs['texts'][key][:n,-slots:].float()
    y=pairs['views'][key][:n,-slots:].float()
    a,b=x.mean(0),y.mean(0)
    residual=x-a
    scale=float(((residual*(y-b)).sum()/residual.square().sum().clamp_min(1e-8)).clamp_min(0.01))
    return {'text_center':a,'image_center':b,'residual_scale':scale}


def schedule(settings):
    count = settings['update_images']
    stages = settings['stages']
    if stages[-1][0]!=settings['updates'] or any(end*count!=size for end,size in stages):
        raise ValueError('Each stage must consume exactly its declared cumulative distinct image families')
    if any(a[0]>=b[0] for a,b in zip(stages,stages[1:])):
        raise ValueError('Stage bounds must be increasing')
    return [end for end,_ in stages]


def stats(rows, contract, pool):
    first = torch.zeros(contract.tokens,contract.channels,dtype=torch.float64)
    energy = 0.
    for start in range(0,len(rows),12):
        records = pool.map(lambda r:feature_for(r,CACHE,contract), rows[start:start+12])
        batch = torch.stack([r.levels[0].float() for r in records])
        first += batch.sum(0,dtype=torch.float64)
        energy += float(batch.square().mean((1,2)).sum(dtype=torch.float64))
    center = first/len(rows)
    variance = energy/len(rows)-float(center.square().mean())
    if variance<=0:
        raise ValueError('Training target variance must be positive')
    return center.float(),variance


def memory():
    terms = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        field, value = line.split(':',1)
        if field in ('MemAvailable','SwapFree','SwapTotal'):
            terms[field] = int(value.split()[0])/2**20
    return terms['MemAvailable'],terms['SwapTotal']-terms['SwapFree']


def wait_for_training_memory(settings, initial_swap, out, completed):
    available, swap = memory()
    maximum_wait = settings.get('memory_wait_seconds', 0)
    deadline = time.monotonic() + maximum_wait
    while available < settings['minimum_available_ram_gib'] and swap - initial_swap <= settings['maximum_new_swap_gib']:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        torch.cuda.empty_cache()
        atomic_json(out/'state.json', {'stage':'waiting_for_memory','step':completed,
            'target_steps':settings['updates'],'available_ram_gib':available,'swap_used_gib':swap})
        time.sleep(min(15, remaining))
        available, swap = memory()
    return available, swap


def json_line(path,row):
    with path.open('a') as f:
        f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')


def trim_metrics(path, step):
    if not path.exists():
        return
    lines = path.read_text().splitlines(keepends=True)
    keep = []
    for line in lines:
        try:
            row=json.loads(line)
        except json.JSONDecodeError:
            break
        if row['step']>step:
            break
        keep.append(line)
    if keep!=lines:
        backup = path.with_name(f'{path.stem}.pre_resume_{time.time_ns()}{path.suffix}')
        shutil.copy2(path,backup)
        temp = path.with_suffix('.tmp')
        temp.write_text(''.join(keep))
        temp.replace(path)


def load_batch(pool, rows, contract, parser, *, warm_teacher=False):
    recs = list(pool.map(lambda row:feature_for(row,CACHE,contract),rows))
    if hasattr(parser,'visual_targets'):
        if warm_teacher:
            raise ValueError('Contextual protocol initialization requires the archived TRAIN graphs')
        y=parser.visual_targets(recs)
        return list(y),y.to(parser.device,dtype=torch.float32)
    return [parser.latents(r,warm_teacher=warm_teacher) for r in recs],torch.stack([r.levels[0].float() for r in recs]).to(parser.device)


def proportions(graph_rows):
    valid = [r for r in graph_rows if r['message'] is not None]
    n = max(1,len(valid))
    return {'attempts':len(graph_rows),'valid':len(valid),
            'valid_fraction':len(valid)/max(1,len(graph_rows)),
            'mean_tokens':sum(len(r['sample_tokens']) for r in graph_rows)/max(1,len(graph_rows)),
            'mean_bytes_valid':sum(r['wire_bytes'] for r in valid)/n,
            'mean_entities_valid':sum(len(r['graph']['nodes']) for r in valid)/n,
            'mean_edges_valid':sum(len(r['graph']['edges']) for r in valid)/n,
            'distinct_valid':len({r['message'] for r in valid}),
            'failure_counts':dict(Counter(r['failure'][:120] for r in graph_rows if r['failure'] is not None))}


def display_eval(path, details):
    cards = []
    for row in details[:24]:
        label = html.escape(row['id'])
        fields = []
        for name in ('student','reference'):
            result = row[name]
            fields.append(f"<td>{html.escape(str(result['failure'] or ''))}<pre>{html.escape(result['raw'])}</pre></td>")
        image = f"<a href='{Path(row['preview_pixels']).as_uri()}'>Photo</a>" if row.get('preview_pixels') else ''
        cards.append(f"<tr><td>{label}<br>{image}</td>{''.join(fields)}</tr>")
    path.write_text('<!doctype html><meta charset="utf-8"><title>GraphBind validation</title>'
                    '<style>body{font:15px system-ui;margin:2rem}td{border-top:1px solid #bbb;padding:1rem;vertical-align:top}'
                    'pre{white-space:pre-wrap;max-width:40vw}</style><h1>Validation graphs</h1>'
                    '<table><tr><th>Image</th><th>Joint generator</th><th>Frozen generator</th></tr>'
                    +''.join(cards)+'</table>')


@torch.no_grad()
def validate(parser, decoder, rows, latents, target, variance, settings, out, step, reference_cache):
    details = []
    sizes = ('spatial_initial','spatial_joint','spatial_control')
    batch = settings['validation_batch']
    regions_available=decoder.tokens==144
    for start in range(0,len(rows),batch):
        indices = range(start,min(start+batch,len(rows)))
        views = [latents[i] for i in indices]
        if start not in reference_cache:
            reference_cache[start] = parser.sample(views,settings['cap'],settings['temperature'],'reference',greedy=True)
        ref = reference_cache[start]
        student = ref if step==0 else parser.sample(views,settings['cap'],settings['temperature'],'student',greedy=True)
        y = target[list(indices)]
        baseline = ((y-decoder.mean).square().mean((1,2))/variance)
        baseline_coarse=spatial_regions(y-decoder.mean).square().mean((1,2,3))/variance if regions_available else None
        groups = {}
        for name,attempts in (('student',student),('reference',ref)):
            examples = [attempt_row(a,rows[i],parser) for i,a in zip(indices,attempts,strict=True)]
            tokens = [decoder.tokens_for(r['message']) if r['message'] is not None else None for r in examples]
            losses, regions = {},{}
            for b in sizes:
                coarse=[]
                losses[b]=decoder.costs(tokens,y,b,variance,baseline,
                                        coarse_results=coarse if regions_available else None).tolist()
                if regions_available:regions[b]=coarse[0].tolist()
            for j,(i,example) in enumerate(zip(indices,examples,strict=True)):
                example['losses'] = {b:values[j] for b,values in losses.items()}
                example['region_losses'] = {b:values[j] for b,values in regions.items()}
                positive = SceneGraph.model_validate(rows[i]['graph'])
                example['partial_source_alignment'] = symbolic_alignment(
                    attempts[j].graph or SceneGraph(nodes=[]),positive)['counts']
            groups[name]=examples
        for j,i in enumerate(indices):
            row=rows[i]
            image=CACHE/'pixels'/Path(row['image_path']).name
            details.append({'id':row['id'],'family':row['source_group'],
                            'preview_pixels':str(image) if image.exists() else None,'base':float(baseline[j]),
                            'region_base':float(baseline_coarse[j]) if regions_available else None,
                            **{name:examples[j] for name,examples in groups.items()}})
    norm=sum(r['base'] for r in details)
    scores={'step':step,'families':len(rows),'train_variance':variance, 'absolute_fve':{},'raw_mse':{},'graphs':{},
            'region_mean_fve':{}}
    for name in ('student','reference'):
        sums={b:sum(r[name]['losses'][b] for r in details) for b in sizes}
        scores['absolute_fve'][name]={b:1-loss/norm for b,loss in sums.items()}
        scores['raw_mse'][name]={b:loss*variance/len(details) for b,loss in sums.items()}
        if regions_available:
            scores['region_mean_fve'][name]={b:1-sum(r[name]['region_losses'][b] for r in details)/
                                              sum(r['region_base'] for r in details) for b in sizes}
        graphs=proportions([r[name] for r in details])
        for key in ('matched_label_nodes','supplied_nodes','matched_edges','supplied_edges'):
            graphs[key]=sum(r[name]['partial_source_alignment'][key] for r in details)
        scores['graphs'][name]=graphs
    scores['generator_gain_fixed_initial_decoder']=family_interval([
        {'family':r['family'],'base':r['base'],
         'gain':r['reference']['losses']['spatial_initial']-r['student']['losses']['spatial_initial']}
        for r in details],'gain','base',settings['seed'],2000)
    if settings.get('context_target'):
        communication = {}
        for r in details:
            student_valid = r['student']['failure'] is None
            reference_valid = r['reference']['failure'] is None
            subset = communication.setdefault(f'{int(student_valid)}{int(reference_valid)}', [])
            subset.append(r['reference']['losses']['spatial_initial'] - r['student']['losses']['spatial_initial'])
        scores['fixed_decoder_gain_by_student_reference_validity'] = {
            key: {'families': len(gains), 'contribution_to_absolute_fve': sum(gains) / norm}
            for key, gains in communication.items()
        }
    scores['generator_gain_fixed_current_decoder']=family_interval([
        {'family':r['family'],'base':r['base'],
         'gain':r['reference']['losses']['spatial_joint']-r['student']['losses']['spatial_joint']}
        for r in details],'gain','base',settings['seed'],2000)
    scores['matched_joint_gain']=family_interval([
        {'family':r['family'],'base':r['base'],
         'gain':r['reference']['losses']['spatial_control']-r['student']['losses']['spatial_joint']}
        for r in details],'gain','base',settings['seed'],2000)
    atomic_json(out/f'validation-{step:06}.json',{'summary':scores,'examples':details})
    display_eval(out/f'validation-{step:06}.html',details)
    json_line(out/'validation.jsonl',scores)
    print('validation',step, 'FVE',scores['absolute_fve'],'valid',
          {k:v['valid'] for k,v in scores['graphs'].items()},flush=True)


def measure_and_update(parser,decoder,bank,attempts,y,base,variance,opt,coarse_weight=0.,reward=None):
    messages=[parser.message(a) for a in attempts]
    prepared={m:decoder.tokens_for(m) for m in dict.fromkeys(messages) if m is not None}
    opt.zero_grad(set_to_none=True)
    costs=decoder.costs([prepared.get(m) for m in messages],y,bank,variance,base,backward=True,
                        coarse_weight=coarse_weight,reward_results=reward)
    count=sum(m is not None for m in messages)
    grad=0.
    if count:
        grad=float(torch.nn.utils.clip_grad_norm_(decoder.parameters_for(bank),1.,error_if_nonfinite=True))
        opt.step()
    opt.zero_grad(set_to_none=True)
    return costs,count,grad


def save_checkpoint(out,step,parser,decoder,optimizers,identity,elapsed,warm_step=0):
    blob = {'identity':identity,'step':step,'elapsed_seconds':elapsed,'warm_step':warm_step,
            'actor':[p.detach() for p in parser.parameters()],
            'reference':[p.detach() for p in parser.parameters('reference')],
            'decoder':decoder.learned_state(),
            'optimizers':{k:o.state_dict() for k,o in optimizers.items()},
            'torch_rng':torch.get_rng_state(),'device_rng':torch.cuda.get_rng_state()}
    destination = out/f'step-{step:06}.pt'
    tmp=destination.with_suffix('.tmp')
    torch.save(blob,tmp)
    tmp.replace(destination)
    atomic_json(out/'latest.json',{'step':step,'path':destination.name,'elapsed_seconds':elapsed})
    return destination


def warm_start(parser,decoder,contract,pool,rows,settings,out,optimizers,identity,variance,start,clock):
    """Pair rich graphs generated by the frozen VLM with the online target, then freeze that protocol."""
    path=out/'warm_teacher_graphs.json'
    records=read(path) if path.exists() else []
    for begin in range(len(records),len(rows),settings['warm_batch']):
        batch=rows[begin:begin+settings['warm_batch']]
        visual,_=load_batch(pool,batch,contract,parser,warm_teacher=True)
        sampled=parser.sample(visual,settings['cap'],settings['temperature'],'reference',greedy=True)
        records.extend(attempt_row(a,r,parser) for a,r in zip(sampled,batch,strict=True))
        atomic_json(path,records)
        atomic_json(out/'state.json',{'stage':'warm_teacher','step':0,'processed_photos':len(records),
                                      'target_photos':len(rows)})
    for r,z in zip(rows,records,strict=True):
        if r['provenance']['image_sha256']!=z['image_sha256']:
            raise ValueError('Warm graphs differ from their registered training photos')
    usable=[i for i,r in enumerate(records) if r['message'] is not None]
    if not usable:
        raise RuntimeError('Frozen teacher emitted no valid graph for proxy initialization')
    actor=optimizers['actor']
    actor.param_groups[0]['lr']=settings['warm_actor_lr']
    trim_metrics(out/'warm_training.jsonl',start)
    for step in range(start,settings['warm_updates']):
        idx=[usable[i%len(usable)] for i in range(step*settings['warm_batch'],(step+1)*settings['warm_batch'])]
        visual,y=load_batch(pool,[rows[i] for i in idx],contract,parser)
        labels=[Attempt(torch.tensor(records[i]['sample_tokens']),records[i]['raw'],
                        SceneGraph.model_validate(records[i]['graph']),None,None) for i in idx]
        lp=parser.log_probabilities(visual,labels,1.,'student')
        actor.zero_grad(set_to_none=True)
        ce=-lp.sum()/sum(len(a.tokens) for a in labels)
        ce.backward()
        torch.nn.utils.clip_grad_norm_(parser.parameters(),1.,error_if_nonfinite=True)
        actor.step()
        actor.zero_grad(set_to_none=True)
        base=(y-decoder.mean).square().mean((1,2))/variance
        error,n,grad=measure_and_update(parser,decoder,'spatial_joint',labels,y,base,variance,
            optimizers['spatial_joint'],settings.get('coarse_weight',0.))
        json_line(out/'warm_training.jsonl',{'step':step+1,'token_cross_entropy':float(ce.detach()),
                  'raw_mse':float(error.mean())*variance,'valid':n,'decoder_grad':grad})
        atomic_json(out/'state.json',{'stage':'warm_training','step':0,'warm_step':step+1,
                    'target_warm_steps':settings['warm_updates'],'valid_teacher_graphs':len(usable)})
        if (step+1)%32==0 and step+1<settings['warm_updates']:
            save_checkpoint(out,0,parser,decoder,optimizers,identity,clock(),warm_step=step+1)
    print('proxy initialization complete',len(usable),'/',len(rows),flush=True)
    parser.snapshot_reference()
    for bank in ('spatial_control','spatial_initial'):
        copy_adapter(parser.base,'spatial_joint',bank)
        decoder.readouts[bank].load_state_dict(decoder.readouts['spatial_joint'].state_dict())
    for optimizer in optimizers.values():
        optimizer.state.clear()
    actor.param_groups[0]['lr']=settings['actor_lr']
    save_checkpoint(out,0,parser,decoder,optimizers,identity,clock(),warm_step=settings['warm_updates'])


def run(settings,out,resume):
    started=time.monotonic()
    context=settings.get('context_target')
    stage_bounds=schedule(settings)
    torch.set_num_threads(6)
    torch.manual_seed(settings['seed'])
    if settings['samples']<2:
        raise ValueError('At least two independent graph samples per photo are required')
    out.mkdir(parents=True,exist_ok=resume)
    provenance = {'initial_decoder_sha256':image_sha256(SOURCE),
                  'calibration_sha256':image_sha256(CALIBRATION),'settings':settings}
    if context:
        provenance['protocol_checkpoint_sha256']=image_sha256(ROOT/context['protocol_checkpoint'])
        if context.get('warm_archive'):
            provenance['warm_archive_sha256']=image_sha256(ROOT/context['warm_archive'])
        if context.get('visual_bridge'):
            provenance['visual_bridge_sha256']=image_sha256(ROOT/context['visual_bridge'])
        if context.get('actor_warm_checkpoint'):
            provenance['actor_warm_sha256']=image_sha256(ROOT/context['actor_warm_checkpoint'])
        if context.get('decoder_warm_checkpoint'):
            provenance['decoder_warm_sha256']=image_sha256(ROOT/context['decoder_warm_checkpoint'])
    if resume:
        if read(out/'settings.json')!=provenance:
            raise ValueError('Resume configuration or initialization differs')
        selected=read(out/'selection.json')
    else:
        selected=select(settings)
        if context and context.get('warm_archive'):
            import_protocol(out,context,selected)
        atomic_json(out/'settings.json',provenance)
        atomic_json(out/'selection.json',selected)
        snapshot=out/'source'
        sources=[Path(__file__),ROOT/'graphbind/nla_native_decoder.py',ROOT/'graphbind/nla_graph.py']
        if context:
            sources.extend((ROOT/'graphbind/nla_contextual.py',ROOT/'experiments/study_graph_representations.py'))
            sources.append(ROOT/'graphbind/relational_optimization.py')
        for p in sources:
            snapshot.mkdir(exist_ok=True)
            shutil.copy2(p,snapshot/p.name)
    contract=NativeFeatureContract()
    parser_config=read(MODEL_CONFIG)
    controller=LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                            local_model_path=parser_config['local_model_path'])
    if context:
        from experiments.study_graph_representations import SCENE, graph_tokens, image_vectors
        from graphbind.nla_contextual import ContextualDecoder, ContextualGraphNLA
        parser=ContextualGraphNLA(controller,settings['rank'],settings['wire'],context['layer'],
                                  context['slots'],graph_tokens,image_vectors)
        actor_checkpoint=context.get('actor_warm_checkpoint',context['protocol_checkpoint'])
        prior=torch.load(ROOT/actor_checkpoint,weights_only=True,map_location='cpu',mmap=True)
        if context.get('actor_warm_checkpoint'):
            old_identity=prior['identity']
            if (old_identity['target_layer'],old_identity['target_slots'])!=(context['layer'],context['slots']):
                raise ValueError('Pretrained contextual actor uses a different representation')
        parser.transfer_protocol(prior)
        del prior
    else:
        parser=NativeGraphNLA(controller,rank=settings['rank'],wire=settings['wire'],decoder_banks=DECODER_BANKS)
    with ThreadPoolExecutor(max_workers=4) as pool:
        if context and context.get('visual_bridge'):
            native=feature_for(selected['train'][0],CACHE,contract)
            template=controller.retask(native.latents,parser.prompt)
            parser.install_bridge(torch.load(ROOT/context['visual_bridge'],weights_only=True,
                                             map_location='cpu',mmap=True),template)
            del native,template
        stats_path = out/'train_stats.pt'
        if resume:
            statistics=torch.load(stats_path,weights_only=True,map_location='cpu')
            center,var=statistics['mean'],statistics['variance']
        else:
            if context:
                areas=selected['train'][:settings['stat_families']]
                fields=torch.cat([load_batch(pool,areas[i:i+8],contract,parser)[1].cpu()
                                  for i in range(0,len(areas),8)])
                center=fields.mean(0)
                var=float((fields-center).square().mean())
                embed=parser.base.get_input_embeddings().weight[:1024].detach().float()
                scale=float(embed.square().mean().sqrt()/fields.square().mean().sqrt())
                statistics={'mean':center,'variance':var,'input_scale':scale,'alignment':context_alignment(context)}
            else:
                center,var=stats(selected['train'][:settings['stat_families']],contract,pool)
                statistics={'mean':center,'variance':var}
            tmp=stats_path.with_suffix('.tmp')
            torch.save(statistics,tmp)
            tmp.replace(stats_path)
        source=torch.load(SOURCE,weights_only=True,map_location='cpu',mmap=True)
        if source['contract_checksum']!=contract.fingerprint():
            raise ValueError('Transferred spatial readout target differs')
        calibration=torch.load(CALIBRATION,weights_only=True,map_location='cpu')
        if context:
            parser.scale=statistics['input_scale']
            decoder=ContextualDecoder(parser,center,statistics['alignment'])
            if not resume and context.get('decoder_warm_checkpoint'):
                bootstrap=torch.load(ROOT/context['decoder_warm_checkpoint'],weights_only=True,
                                     mmap=True,map_location='cpu')
                if bootstrap['identity']['target_layer']!=context['layer'] or bootstrap['identity']['target_slots']!=context['slots']:
                    raise ValueError('Pretrained contextual readout uses a different representation')
                decoder.restore(bootstrap['decoder'])
        else:
            decoder=NativeSpatialDecoder(parser,contract,source['learned'],calibration,center,
                                         cross_width=settings.get('decoder_cross_width',0))
        del source,calibration
        identity={'native':contract.fingerprint(),'parser_prompt':parser.prompt,'decoder_prompt':DECODER_PROMPT,
                  'training_selection_sha256':image_sha256(out/'selection.json'),
                  'training_stats_sha256':image_sha256(stats_path),'<settings>':provenance}
        if context:
            identity.update(target_context=SCENE,target_layer=context['layer'],target_slots=context['slots'])
        if resume:
            if read(out/'contract.json')!=identity:
                raise ValueError('Resume changes the objective or graph channel')
        else:
            atomic_json(out/'contract.json',identity)
        optimizers={'actor':torch.optim.AdamW(parser.parameters(),lr=settings['actor_lr'],weight_decay=0.)}
        for bank in ('spatial_joint','spatial_control'):
            adapters=bank_parameters(parser.base,bank)
            if context:
                from graphbind.relational_adapters import AdapterBankLinear
                lm=parser.base.model.language_model
                adapters=[p for layer in lm.layers[:context['layer']] for module in layer.modules()
                          if isinstance(module,AdapterBankLinear) for p in (module.a[bank],module.b[bank])]
            optimizers[bank]=torch.optim.AdamW([
                {'params':adapters,'lr':settings['decoder_adapter_lr']},
                {'params':decoder.readouts[bank].parameters(),'lr':settings['decoder_head_lr']}],weight_decay=0.)
        elapsed,start,warm_step=0.,0,0
        if resume:
            latest=read(out/'latest.json')
            ck=torch.load(out/latest['path'],weights_only=True,map_location='cpu',mmap=True)
            if ck['identity']!=identity:
                raise ValueError('Checkpoint and run contracts differ')
            with torch.no_grad():
                for part in ('actor','reference'):
                    params=parser.parameters() if part=='actor' else parser.parameters('reference')
                    for p,x in zip(params,ck[part],strict=True):
                        p.copy_(x)
                decoder.restore(ck['decoder'])
            for bank,opt in optimizers.items():
                opt.load_state_dict(ck['optimizers'][bank])
            torch.set_rng_state(ck['torch_rng'])
            torch.cuda.set_rng_state(ck['device_rng'])
            start,elapsed=ck['step'],ck['elapsed_seconds']
            warm_step=ck.get('warm_step',0)
            del ck
            trim_metrics(out/'training.jsonl',start)
            trim_metrics(out/'validation.jsonl',start)
            trim_metrics(out/'samples.jsonl',start)
        else:
            parser.snapshot_reference()
            save_checkpoint(out,0,parser,decoder,optimizers,identity,time.monotonic()-started)
        if start==0 and warm_step<settings.get('warm_updates',0):
            warm_start(parser,decoder,contract,pool,selected['warm'],settings,out,optimizers,
                       identity,var,warm_step,lambda: elapsed+time.monotonic()-started)
        available,initial_swap=memory()
        eval_latents,eval_y=load_batch(pool,selected['val'],contract,parser)
        reference_cache={}
        def assessment(step,n):
            validate(parser,decoder,selected['val'][:n],eval_latents[:n],eval_y[:n],var,
                     settings,out,step,reference_cache)
        n_initial=settings['initial_validation_families']
        if start==0 and not (out/'validation-000000.json').is_file():
            atomic_json(out/'state.json',{'stage':'initial_validation','step':0,'target_steps':settings['updates']})
            assessment(0,n_initial)
        limit=elapsed+settings['max_wall_hours']*3600 if resume else settings['max_wall_hours']*3600
        completed=start
        initial_clock=time.monotonic()
        stop='completed'
        for step in range(start,settings['updates']):
            if elapsed+time.monotonic()-started>=limit:
                stop='wall_budget'
                break
            available,swap=wait_for_training_memory(settings,initial_swap,out,completed)
            if available<settings['minimum_available_ram_gib'] or swap-initial_swap>settings['maximum_new_swap_gib']:
                stop='memory_guard'
                break
            k,ni=settings['samples'],settings['update_images']
            rows=selected['train'][step*ni:(step+1)*ni]
            latents,target=load_batch(pool,rows,contract,parser)
            repeated=target.repeat_interleave(k,0)
            inputs=[p for p in latents for _ in range(k)]
            base=((repeated-decoder.mean).square().mean((1,2))/var).detach()
            torch.manual_seed(settings['seed']+1000+step)
            attempts=parser.sample(inputs,settings['cap'],settings['temperature'],'student')
            if step==0:
                control=attempts
            else:
                torch.manual_seed(settings['seed']+1000+step)
                control=parser.sample(inputs,settings['cap'],settings['temperature'],'reference')
            reward=[]
            coarse_weight=settings.get('coarse_weight',0.)
            joint_loss,nj,gradj=measure_and_update(parser,decoder,'spatial_joint',attempts,
                repeated,base,var,optimizers['spatial_joint'],coarse_weight,reward)
            control_loss,nc,gradc=measure_and_update(parser,decoder,'spatial_control',control,
                repeated,base,var,optimizers['spatial_control'],coarse_weight)
            invalid=torch.tensor([a.failure is not None for a in attempts],device=parser.device)
            with torch.no_grad():
                ref=parser.log_probabilities(inputs,attempts,settings['temperature'],'reference')
            optimizer=optimizers['actor']
            optimizer.zero_grad(set_to_none=True)
            logp=parser.log_probabilities(inputs,attempts,settings['temperature'],'student')
            if step==0:
                # The detached BF16 path can select a different SDPA kernel from the gradient path.
                # Check that both banks are exactly equal, then use the true zero log ratio at initialization.
                if not all(torch.equal(a,b) for a,b in zip(parser.parameters(),parser.parameters('reference'),strict=True)):
                    raise RuntimeError('Initial policy differs from its frozen reference')
                mismatch=(logp.detach()-ref).abs()
                lengths=torch.tensor([len(a.tokens) for a in attempts],device=parser.device)
                per_token=float((mismatch/lengths).max())
                atomic_json(out/'initial_likelihood_replay.json',{
                    'banks_exact':True, 'max_nats':float(mismatch.max()), 'max_nats_per_token':per_token})
                if per_token>0.015:
                    raise RuntimeError(f'Initial BF16 likelihood replay differs by {per_token:.5f} nats per token')
                ref=logp.detach()
            objective=reward[0]
            if settings.get('log_reconstruction_cost',False):
                objective=objective.clamp_min(1e-6).log()
            if settings.get('dominate_failed_transmissions'):
                rewards=graph_communication_cost(objective.reshape(ni,k),invalid.reshape(ni,k),
                                                  settings['failure_cost']).flatten()
            else:
                rewards=objective+invalid*settings['failure_cost']
            floor=settings.get('advantage_std_floor')
            adv=torch.cat([valid_group_advantages(c,p,q,settings['kl'])/
                           (c.std(unbiased=False).clamp_min(floor) if floor is not None else 1.)
                           for c,p,q in zip(rewards.split(k),logp.split(k),ref.split(k),strict=True)])
            (adv*logp).mean().backward()
            grada=float(torch.nn.utils.clip_grad_norm_(parser.parameters(),1.,error_if_nonfinite=True))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            completed=step+1
            stage=next(i+1 for i,b in enumerate(stage_bounds) if completed<=b)
            value={'step':completed,'stage':stage,'cumulative_unique_train_photos':completed*ni,
                   'photos':[r['id'] for r in rows], 'valid':nj,'control_valid':nc,'attempts':ni*k,
                   'raw_mse_joint':float(joint_loss.mean())*var,'raw_mse_control':float(control_loss.mean())*var,
                   'absolute_fve_joint':float(1-joint_loss.sum()/base.sum()),
                   'absolute_fve_control':float(1-control_loss.sum()/base.sum()),
                   'mean_sample_log_ratio_nats':float((logp.detach()-ref).mean()),
                   'actor_grad':grada,'decoder_grad':gradj,'control_decoder_grad':gradc,
                   'actor_nonzero_advantages':int(torch.count_nonzero(adv)),
                   'mean_tokens':sum(len(a.tokens) for a in attempts)/(ni*k),
                   'mean_nodes_valid':sum(len(a.graph.nodes) for a in attempts if a.graph is not None)/max(1,nj),
                   'mean_edges_valid':sum(len(a.graph.edges) for a in attempts if a.graph is not None)/max(1,nj),
                   'train_seconds':elapsed+time.monotonic()-started,'step_seconds':time.monotonic()-initial_clock,
                   'available_ram_gib':available,'swap_used_gib':swap}
            json_line(out/'training.jsonl',value)
            if completed<=8 or completed%16==0:
                ids=[r for r in rows for _ in range(k)]
                json_line(out/'samples.jsonl',{'step':completed,
                    'student':[attempt_row(a,r,parser) for a,r in zip(attempts,ids,strict=True)],
                    'reference':[attempt_row(a,r,parser) for a,r in zip(control,ids,strict=True)]})
            atomic_json(out/'state.json',{'stage':'training','target_steps':settings['updates'],**value})
            print(completed,'stage',stage,'valid',nj,nc,'/',ni*k,'FVE',round(value['absolute_fve_joint'],4),
                  'actor grad',round(grada,5),'seconds',round(value['step_seconds'],1),flush=True)
            eval_step=completed in settings['validation_steps'] or completed%settings['validation_interval']==0
            if completed in (1,8) or eval_step or completed%settings['checkpoint_interval']==0:
                save_checkpoint(out,completed,parser,decoder,optimizers,identity,elapsed+time.monotonic()-started)
            if eval_step:
                assessment(completed,n_initial if completed<32 else settings['validation_families'])
            initial_clock=time.monotonic()
        if completed and read(out/'latest.json')['step']<completed:
            save_checkpoint(out,completed,parser,decoder,optimizers,identity,elapsed+time.monotonic()-started)
        if stop=='completed' and not (out/f'validation-{completed:06}.json').exists():
            assessment(completed,settings['validation_families'])
        if stop=='completed' and selected.get('confirmation'):
            confirm=out/'confirmation'
            confirm.mkdir(exist_ok=True)
            rows=selected['confirmation']
            lat,y=load_batch(pool,rows,contract,parser)
            validate(parser,decoder,rows,lat,y,var,settings,confirm,completed,{})
        atomic_json(out/'state.json',{'stage':stop,'step':completed,'target_steps':settings['updates'],
                    'elapsed_seconds':elapsed+time.monotonic()-started})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('config',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--resume',action='store_true')
    args=cli.parse_args()
    run(read(args.config),args.out.resolve(),args.resume)

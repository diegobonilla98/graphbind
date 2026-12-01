from pathlib import Path
import hashlib
import json
import os
import time
import torch
from transformers import StoppingCriteria, StoppingCriteriaList
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.json_grammar import JSONGrammar
from graphbind.latent_graph_lm import GraphSampleError, LatentGraphLM, parse_graph_json
from graphbind.latent_graph_reporting import render_semantic_graphs
from graphbind.pretraining_pilot import PilotNotifications
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder, load_reset_checkpoint
from graphbind.relational_data import reset_vocabulary
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.relational_generation_audit import prime_json_prefix, inventory_prefix_tokens
from graphbind.relational_training import CycleBudget, memory_guard
from graphbind.schema import SceneGraph
from graphbind.symbolic_audit import symbolic_alignment


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/relational_reset.json'
DESTINATION = Path('/home/boni/projects/graphbind/runs/relational_inventory_prefix_20261106_v30')
MAXIMUM_NEW_TOKENS = 1024
MAXIMUM_SECONDS = 1800
RUN_PRETRAINED_CONTROLS = False
RUN_STOCHASTIC_CONTROLS = True


class ProbeProgress(StoppingCriteria):
    def __init__(self, controller, prompt_length: int, generated_start: int, observe):
        self.controller=controller;self.prompt_length=prompt_length;self.generated_start=generated_start;self.observe=observe

    def __call__(self,input_ids,scores,**kwargs):
        count=input_ids.shape[-1]-self.generated_start
        if count%64==0:
            retained=input_ids[0,self.prompt_length:].detach().cpu()
            self.controller.last_generation={'text':self.controller.processor.tokenizer.decode(retained,skip_special_tokens=True),'tokens':retained}
            self.observe(count)
        return torch.zeros(input_ids.shape[0],device=input_ids.device,dtype=torch.bool)


@torch.inference_mode()
def probe(settings: dict) -> dict:
    if DESTINATION.exists():raise FileExistsError('Retain the previous inventory intervention; choose a new destination')
    DESTINATION.mkdir(parents=True);source=Path(settings['output_dir']);started=time.monotonic()
    budget=CycleBudget(source,settings['budget_seconds']);budget.activate('evaluation')
    guard={**settings,'output_dir':str(DESTINATION)}
    notifier=PilotNotifications(DESTINATION,settings['telegram'])
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
    def observe(count: int) -> None:
        budget.tick();memory_guard(guard)
        if time.monotonic()-started>MAXIMUM_SECONDS:raise RuntimeError('Bounded supplied-inventory probe reached1800seconds')
        atomic_json(DESTINATION/'progress.json',{'new_tokens':count,'seconds':time.monotonic()-started})
    try:
        memory_guard(guard)
        checkpoint=source/'supervised_initialization.pt'
        atomic_json(DESTINATION/'provenance.json',{'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'snapshot_root':str(ROOT),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'given_inputs':'Source positive object labels/attributes and inventory only, plus frozen image features. No supplied edges.',
            'scope':'ANNOTATION-ASSISTED diagnostic, not actual image-to-graph inference. No weights update, final-family access or production graph-size restriction.'})
        controller=LatentGraphLM(settings['model_id'],settings['revision'],local_model_path=settings['local_model_path'],max_pixels=384**2)
        controller.progress_callback=lambda value:observe(value['generated_tokens'])
        model=RelationalFeatureAutoencoder(controller,reset_vocabulary(settings),NativeFeatureContract(),settings['adapter_rank'],settings['context_limit'])
        load_reset_checkpoint(checkpoint,model,restore_rng=False);model.eval()
        selection=json.loads((source/'selection.json').read_text())
        rows=[next(r for r in selection['splits']['dev'] if r['id']==key)
            for key in ['gqa:2399095','psg:2330898','psg:2343935','gqa:2416315']]
        eos=model.base.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
        tokenizer=controller.processor.tokenizer;grammar=JSONGrammar(tokenizer,sorted(eos));results={}
        for arm in ['spatial','pooled']:
            records=[]
            for row in rows:
                controller.last_generation={}
                target=SceneGraph.model_validate(row['graph'])
                wire=canonical_graph_json(target,include_edges=False)
                prefix_ids,prefix=inventory_prefix_tokens(tokenizer,wire)
                teacher_ids=tokenizer.encode(canonical_graph_json(target),add_special_tokens=False)
                if prefix_ids.tolist()!=teacher_ids[:len(prefix_ids)]:
                    raise ValueError('Diagnostic prefix tokenization differs from teacher continuation; no capacity claim is valid')
                features=feature_for(row,source,model.contract);latents=features.parser_latents(arm)
                inputs={key:value.to(controller.device).clone() for key,value in latents.tensors.items()}
                original_length=inputs['input_ids'].shape[-1]
                allowed=prime_json_prefix(grammar.prefix_function(model.schema),inputs['input_ids'][0].cpu(),prefix_ids)
                suffix=prefix_ids.to(controller.device)[None]
                inputs['input_ids']=torch.cat([inputs['input_ids'],suffix],-1)
                inputs['attention_mask']=torch.cat([inputs['attention_mask'],torch.ones_like(suffix)],-1)
                if 'mm_token_type_ids' in inputs:inputs['mm_token_type_ids']=torch.cat([inputs['mm_token_type_ids'],torch.zeros_like(suffix)],-1)
                start=inputs['input_ids'].shape[-1]
                criteria=StoppingCriteriaList([ProbeProgress(controller,original_length,start,observe)])
                base={'id':row['id'],'family':row['source_group'],'arm':arm,'assisted':True,
                    'image_path':str(source/'pixels'/Path(row['image_path']).name),'supplied_inventory_prefix':prefix,
                    'prefix_matches_teacher_token_boundary':True,
                    'source_positive_edges':sum(e.status=='present' for e in target.edges)}
                try:
                    with model.adapter(f'{arm}_parser'),controller.cached_vision(latents):
                        output=model.base.generate(**inputs,pixel_values=torch.zeros(1,device=controller.device),do_sample=False,
                            use_cache=True,max_new_tokens=MAXIMUM_NEW_TOKENS,prefix_allowed_tokens_fn=allowed,stopping_criteria=criteria)
                    text=tokenizer.decode(output[0,original_length:],skip_special_tokens=True)
                    controller.last_generation={'text':text,'tokens':output[0,original_length:].cpu()}
                    if int(output[0,-1]) not in eos:raise GraphSampleError('Unfinished supplied-inventory continuation; no partial graph accepted')
                    graph=parse_graph_json(text)
                    value={**base,'status':'valid_complete_graph','prediction':graph.model_dump(),'raw_text':text,
                        'new_tokens':output.shape[-1]-start,'symbolic_audit':symbolic_alignment(graph,target)}
                except (GraphSampleError,ValueError,TypeError) as error:
                    value={**base,'status':'failed_graph','error':str(error),'raw_text':controller.last_generation.get('text')}
                records.append(value);atomic_json(DESTINATION/arm/(row['id'].replace(':','_')+'.json'),value)
                budget.tick();memory_guard(guard)
            valid=[v for v in records if v['status']=='valid_complete_graph'];matched=sum(v['symbolic_audit']['counts']['matched_edges'] for v in valid)
            total=sum(v['source_positive_edges'] for v in records)
            results[arm]={'records':records,'valid':len(valid),'total':len(records),'matched_positive_edges':matched,
                'supplied_positive_edges_all_attempted':total,'positive_edge_coverage':matched/max(1,total),'assisted':True}
            atomic_json(DESTINATION/arm/'summary.json',results[arm])
            if valid:
                image=DESTINATION/f'{arm}_assisted_examples.png'
                render_semantic_graphs(valid,image,f'ANNOTATION-ASSISTED {arm}: supplied inventory, generated edges',
                    'Source inventory provided. Diagnostic only; not actual image-to-graph prediction. No source edges supplied.')
                notifier.send(f'GraphBind supplied-inventory diagnostic {arm}: {len(valid)}/{len(records)} complete, {matched}/{total} supplied positives recovered. ANNOTATION-ASSISTED; no claim of actual parser fidelity.',photo=image)
        stochastic={}
        for arm in (['spatial','pooled'] if RUN_STOCHASTIC_CONTROLS else []):
            row=rows[0];features=feature_for(row,source,model.contract);target=SceneGraph.model_validate(row['graph']);draws=[]
            for draw in range(4):
                base={'id':row['id'],'family':row['source_group'],'arm':arm,'draw':draw,'assisted':False,
                    'scope':'Independent stochastic full-graph AE forward at temperature0.7 on one development image. No supplied inventory, no optimizer update;1024-token diagnostic budget.'}
                try:
                    graph,trace=model.generate_graph(features,arm,True,.7,MAXIMUM_NEW_TOKENS)
                    reconstruction=model.reconstruct(graph,arm)
                    value={**base,'status':'valid_complete_graph','prediction':graph.model_dump(),
                        'raw_text':controller.last_generation.get('text'),'tokens':len(trace.tokens),
                        'canonical_graph':canonical_graph_json(graph),
                        'normalized_mse':float(model.normalized_mse(reconstruction,features.values(arm).to(controller.device).clone(),arm)),
                        'symbolic_audit':symbolic_alignment(graph,target)}
                except (GraphSampleError,ValueError,TypeError) as error:
                    value={**base,'status':'failed_graph','error':str(error),'raw_text':controller.last_generation.get('text')}
                draws.append(value);atomic_json(DESTINATION/'stochastic'/arm/f'draw_{draw}.json',value)
                budget.tick();memory_guard(guard)
            valid=[v for v in draws if v['status']=='valid_complete_graph'];costs=[v['normalized_mse'] for v in valid]
            stochastic[arm]={'records':draws,'valid':len(valid),'total':4,'four_complete_samples':len(valid)==4,
                'distinct_complete_canonical_graphs':len({v['canonical_graph'] for v in valid}),
                'mse_range_valid_only':[min(costs),max(costs)] if costs else None,
                'scope':'One selected development family, four actual independent graph draws, same native features reconstructed through the strict graph boundary. Not a joint training or population-level fidelity result.'}
            atomic_json(DESTINATION/'stochastic'/arm/'summary.json',stochastic[arm])
            notifier.send(f'GraphBind stochastic {arm} diagnostic: {len(valid)}/4 complete independent graphs on the earlier cow failure; no optimizer update. This tests sampling separately from greedy runaway generation.')
        pretrained={}
        for arm in (['spatial','pooled'] if RUN_PRETRAINED_CONTROLS else []):
            records=[]
            for row in [rows[0],rows[2]]:
                features=feature_for(row,source,model.contract);target=SceneGraph.model_validate(row['graph'])
                base={'id':row['id'],'family':row['source_group'],'arm':arm,'assisted':False,
                    'parser':'frozen_pretrained_no_adapter','image_path':str(source/'pixels'/Path(row['image_path']).name),
                    'source_positive_edges':sum(e.status=='present' for e in target.edges)}
                try:
                    with model.adapter(None):
                        text,tokens=controller.generate_text(features.parser_latents(arm),sample=False,
                            token_budget=MAXIMUM_NEW_TOKENS,chunk_tokens=MAXIMUM_NEW_TOKENS,output_schema=model.schema)
                    graph=parse_graph_json(text)
                    value={**base,'status':'valid_complete_graph','prediction':graph.model_dump(),'raw_text':text,
                        'new_tokens':len(tokens),'symbolic_audit':symbolic_alignment(graph,target)}
                except (GraphSampleError,ValueError,TypeError) as error:
                    value={**base,'status':'failed_graph','error':str(error),'raw_text':controller.last_generation.get('text')}
                records.append(value);atomic_json(DESTINATION/'pretrained'/arm/(row['id'].replace(':','_')+'.json'),value)
                budget.tick();memory_guard(guard)
            valid=[v for v in records if v['status']=='valid_complete_graph'];matched=sum(v['symbolic_audit']['counts']['matched_edges'] for v in valid)
            total=sum(v['source_positive_edges'] for v in records)
            pretrained[arm]={'records':records,'valid':len(valid),'total':len(records),'matched_positive_edges':matched,
                'supplied_positive_edges_all_attempted':total,'positive_edge_coverage':matched/max(1,total),
                'scope':'Two development cases selected to diagnose the earlier failure/success contrast. Frozen base parser, same features/prompt/full-graph grammar. Not a representative benchmark or source admission.'}
            atomic_json(DESTINATION/'pretrained'/arm/'summary.json',pretrained[arm])
            if valid:
                image=DESTINATION/f'{arm}_pretrained_examples.png'
                render_semantic_graphs(valid,image,f'Frozen pretrained {arm} parser: two diagnostic cases',
                    'No parser adapter. Full graph generation from native image features. Diagnostic cases, not a benchmark.')
                notifier.send(f'GraphBind frozen-base control {arm}: {len(valid)}/2 complete, {matched}/{total} supplied positives on two selected development cases. No inventory supplied, no parser SFT adapter.',photo=image)
        result={'status':'completed_assisted_diagnostic','seconds':time.monotonic()-started,'arms':results,
            'pretrained_parser_controls':pretrained,'stochastic_parser_controls':stochastic,'new_training_updates':0,
            'scope':'Four fixed development families. Supplied inventories expose edge generation separately. All source edges are held out of the conditioning prefix. Natural labels remain partial; no precision is computed.'}
        atomic_json(DESTINATION/'result.json',result);return result
    finally:
        budget.tick(enforce=False);notifier.close()


if __name__=='__main__':
    print(json.dumps({key:value for key,value in probe(json.loads(CONFIG.read_text())).items() if key!='arms'},indent=2))

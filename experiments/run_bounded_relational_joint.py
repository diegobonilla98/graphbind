from pathlib import Path
import hashlib
import json
import math
import os
import subprocess
import time
import torch
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.pretraining_pilot import PilotNotifications, ram_snapshot
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder, load_reset_checkpoint, save_reset_checkpoint
from graphbind.relational_continuation import continued_budget
from graphbind.relational_data import reset_vocabulary
from graphbind.relational_evaluation import actual_predictions, feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.relational_optimization import joint_update, make_optimizer
from graphbind.relational_training import CycleBudget, memory_guard, _notify_predictions, _pilot_gate


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/relational_reset.json'
DESTINATION=Path('/home/boni/projects/graphbind/runs/relational_joint_20261106_v32')
CONTROLLED_STUDY=Path('/home/boni/projects/graphbind/runs/controlled_relational_decoder_20261106_v31')
MAXIMUM_IMAGES_PER_ARM=2
DEVELOPMENT_GENERATION_TOKENS=1024


class ArmDeadline(RuntimeError):
    pass


def run(settings: dict) -> dict:
    source=Path(settings['output_dir'])
    if DESTINATION.exists():raise FileExistsError('Retain previous bounded joint attempts; choose a new destination')
    if not (CONTROLLED_STUDY/'result.json').exists() and not (CONTROLLED_STUDY/'failure.json').exists():
        raise RuntimeError('Finish the controlled decoder study before sharing its original budget ledger')
    worker=subprocess.run(['systemctl','--user','show','graphbind-controlled-relational-decoder-20261106-v31.service',
        '-p','MainPID','--value'],capture_output=True,text=True,check=True)
    if worker.stdout.strip() not in {'0',''}:
        raise RuntimeError('Controlled decoder process is still active; do not race its GPU or budget ledger')
    previous=json.loads((source/'budget.json').read_text());limits=dict(previous['limits'])
    for phase in ['diagnostics','warmstart']:limits[phase]=math.ceil(previous['used_seconds'][phase])+60
    limits['joint']=previous['maximum_total_seconds']-sum(value for key,value in limits.items() if key!='joint')
    if limits['joint']-previous['used_seconds']['joint']<600:
        raise RuntimeError('No meaningful balanced joint pass fits the original24-hour cap; no budget reset or increase')
    revised=continued_budget(previous,limits)
    DESTINATION.mkdir(parents=True)
    atomic_json(DESTINATION/'budget_reallocation.json',{'original':previous,'reallocated':revised,
        'scope':'Only unused diagnostics/warmstart time moves to joint work; original24h total and all spent time are preserved. Evaluation allocation stays unchanged.'})
    atomic_json(source/'budget_reallocation_20261106.json',{'pilot_directory':str(DESTINATION),'original':previous,'reallocated':revised})
    atomic_json(source/'budget.json',revised)
    settings={**settings,'budget_seconds':limits}
    atomic_json(DESTINATION/'settings.json',{'source_settings':settings,'maximum_images_per_arm':MAXIMUM_IMAGES_PER_ARM,
        'joint_generation_token_budget':settings['generation_token_budget'],'development_generation_token_budget':DEVELOPMENT_GENERATION_TOKENS,
        'graph_label_supervision':False,'samples_per_update':4,'final_families_evaluated':False,'checkpoint_promotion':False})
    budget=CycleBudget(source,limits);budget.activate('evaluation')
    notifier=PilotNotifications(DESTINATION,settings['telegram']);controller=None
    guard={**settings,'output_dir':str(DESTINATION)};deadline=None
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
    def progress(value: dict) -> None:
        budget.tick();memory_guard(guard)
        atomic_json(DESTINATION/'generation_progress.json',value)
        if deadline is not None and time.monotonic()>deadline:
            raise ArmDeadline('Per-arm joint compute allowance ended; unfinished proposal retained and no partial group updated')
    try:
        memory_guard(guard)
        checkpoint=source/'supervised_initialization.pt'
        atomic_json(DESTINATION/'provenance.json',{'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'snapshot_root':str(ROOT),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'controlled_decoder_weights_adopted':False,'normalization':'Original natural TRAIN-only fixed statistics from the completed supervised snapshot.',
            'objective':'Same frozen native image features -> complete discrete relational graph -> same features; pre-update MSE rewards, independent four-sample leave-one-out baseline, original semantic-reference policy KL.'})
        controller=LatentGraphLM(settings['model_id'],settings['revision'],local_model_path=settings['local_model_path'],max_pixels=384**2)
        controller.progress_callback=progress
        model=RelationalFeatureAutoencoder(controller,reset_vocabulary(settings),NativeFeatureContract(),settings['adapter_rank'],settings['context_limit'])
        load_reset_checkpoint(checkpoint,model,restore_rng=True);model.enable_checkpointing()
        for arm in ['pooled','spatial']:model.snapshot_reference(arm)
        selection=json.loads((source/'selection.json').read_text())
        dev=[next(row for row in selection['splits']['dev'] if row['id']==key)
            for key in ['gqa:2399095','psg:2330898','psg:2343935','gqa:2416315']]
        joint=[];seen=set()
        registry=json.loads((Path(settings['data_dir'])/'families.json').read_text())
        for dataset in ['gqa','psg']:
            row=next(row for row in selection['splits']['joint'] if row['provenance']['dataset']==dataset and row['source_group'] not in seen)
            registered=registry[row['provenance']['canonical_image']]
            if registered['split']!='train' or registered['quarantined'] or registered['source_group']!=row['source_group']:
                raise ValueError('Current source-family registry disallows a selected joint image')
            joint.append(row);seen.add(row['source_group'])
        if seen&{row['source_group'] for row in dev}:raise ValueError('Joint training/development families overlap')
        atomic_json(DESTINATION/'selection.json',{'joint_rows':joint,'development_rows':dev,
            'scope':'Two distinct previously reserved TRAIN families, one GQA/one PSG. No graph label enters joint loss. Four already inspected development families are diagnostics, not a final benchmark.'})
        before={}
        for arm in ['spatial','pooled']:
            atomic_json(DESTINATION/'state.json',{'stage':'pre_joint_development_audit','arm':arm})
            before[arm]=actual_predictions(model,dev,source,arm,DESTINATION/'before'/arm,DEVELOPMENT_GENERATION_TOKENS)
            _notify_predictions(notifier,before[arm]['records'],DESTINATION/f'before_{arm}.png',f'Before bounded joint continuation: actual {arm} graphs')
        save_reset_checkpoint(DESTINATION/'initial.pt',model,{'stage':'supervised_semantic_reference_for_bounded_joint'})
        budget.activate('joint');results={}
        notifier.send(f'GraphBind bounded joint continuation: original24h cap unchanged; unused earlier allowances give {budget.remaining("joint")/60:.1f}min. At most2 TRAIN images/arm, four complete independent graphs/update, MSE+reference KL only. This is a small exploratory pilot, not128 updates or a fidelity pass.')
        for arm in ['spatial','pooled']:
            actor=make_optimizer(model,arm,'parser',settings['joint_learning_rate'])
            decoder=make_optimizer(model,arm,'graph',settings['joint_learning_rate'])
            allowance=.9*budget.remaining('joint')/(2 if arm=='spatial' else 1);deadline=time.monotonic()+allowance
            metrics=[];failed=[]
            for index,row in enumerate(joint[:MAXIMUM_IMAGES_PER_ARM]):
                if time.monotonic()>=deadline:break
                proposal_count=[0]
                features=feature_for(row,source,model.contract)
                def sampler():
                    attempt=proposal_count[0];proposal_count[0]+=1
                    path=DESTINATION/'proposals'/arm/f'image_{index}_attempt_{attempt}.json'
                    try:
                        graph,trace=model.generate_graph(features,arm,True,settings['temperature'],settings['generation_token_budget'])
                        atomic_json(path,{'id':row['id'],'status':'valid_complete_proposal','prediction':graph.model_dump(),
                            'raw_text':controller.last_generation.get('text'),'generated_tokens':len(trace.tokens)})
                        return graph,trace
                    except BaseException as error:
                        atomic_json(path,{'id':row['id'],'status':'failed_or_interrupted_proposal','error_type':type(error).__name__,
                            'error':str(error),'raw_text':controller.last_generation.get('text'),
                            'generated_tokens':len(controller.last_generation.get('tokens',[]))})
                        raise
                try:
                    metric=joint_update(model,features,arm,actor,decoder,4,settings['reference_kl_weight'],settings['temperature'],
                        settings['generation_token_budget'],DESTINATION/'failures'/f'{arm}_{index}.json',sampler=sampler)
                    graphs=metric.pop('graphs');atomic_json(DESTINATION/'joint_graphs'/f'{arm}_{index}.json',{'id':row['id'],'graphs':graphs})
                    metrics.append({'id':row['id'],**metric})
                except ArmDeadline as error:
                    failed.append({'id':row['id'],'reason':str(error),'no_update_for_this_group':True});break
                except Exception as error:
                    failed.append({'id':row['id'],'reason':str(error),'error_type':type(error).__name__})
                    atomic_json(DESTINATION/'failures'/f'{arm}_{index}_error.json',failed[-1]);break
                budget.tick();memory_guard(guard)
                state={'stage':'joint','arm':arm,'updates':len(metrics),'maximum_images':MAXIMUM_IMAGES_PER_ARM,
                    'metric':metrics[-1],'graph_label_supervision':False,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,**ram_snapshot()}
                atomic_json(DESTINATION/'state.json',state)
                notifier.send(f'GraphBind actual joint {arm}: {len(metrics)}/{MAXIMUM_IMAGES_PER_ARM}, MSE {metric["normalized_mse"]:.5f}, actor/decoder gradients {metric["actor_gradient_norm"]:.3g}/{metric["decoder_gradient_norm"]:.3g}, raw reference sequence log ratio {metric["reference_sequence_log_ratio_nats"]:.3g}nats. Four full sampled graphs retained; no graph labels.')
            deadline=None
            save_reset_checkpoint(DESTINATION/f'joint_{arm}.pt',model,{'stage':'completed_bounded_joint_pass','arm':arm,'metrics':metrics,'failed_groups':failed},
                {'parser':actor,'graph':decoder})
            results[arm]={'updates':len(metrics),'metrics':metrics,'failed_groups':failed}
            atomic_json(DESTINATION/f'{arm}_training_result.json',results[arm])
        budget.activate('evaluation');after={}
        for arm in ['spatial','pooled']:
            atomic_json(DESTINATION/'state.json',{'stage':'post_joint_development_audit','arm':arm})
            after[arm]=actual_predictions(model,dev,source,arm,DESTINATION/'after'/arm,DEVELOPMENT_GENERATION_TOKENS)
            _notify_predictions(notifier,after[arm]['records'],DESTINATION/f'after_{arm}.png',f'After bounded joint continuation: actual {arm} graphs')
            results[arm]['candidate_passes_small_development_gate']=_pilot_gate(before[arm],after[arm])
        report={'status':'completed_bounded_joint_pilot','training':results,'before':before,'after':after,
            'checkpoint_promoted':False,'final_families_evaluated':False,'automatic_scaling':False,'new_paid_annotations':False,
            'scope':'At most two actual TRAIN image updates/arm, source-balanced and within carried original24h. Four inspected development families support diagnostics only; no final benchmark, precision or solved graph-fidelity claim. Controlled-only decoder weights are not used.'}
        atomic_json(DESTINATION/'result.json',report);atomic_json(DESTINATION/'state.json',{'stage':'completed_bounded_joint_pilot'})
        notifier.send(f'GraphBind bounded joint pilot complete: spatial {results["spatial"]["updates"]}, pooled {results["pooled"]["updates"]} actual updates. Both pre/post full graph galleries retained; no checkpoint promotion, final-family evaluation or scaling.')
        return report
    except BaseException as error:
        atomic_json(DESTINATION/'failure.json',{'error_type':type(error).__name__,'error':str(error),
            'raw_text':controller.last_generation.get('text') if controller is not None else None})
        notifier.send(f'GraphBind bounded joint continuation stopped: {type(error).__name__}: {error}. Original24h ledger and all proposals/checkpoints remain retained.')
        raise
    finally:
        budget.tick(enforce=False);notifier.close()


if __name__=='__main__':
    result=run(json.loads(CONFIG.read_text()))
    print(json.dumps({key:value for key,value in result.items() if key not in {'training','before','after'}},indent=2))

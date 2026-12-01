from collections import defaultdict
from pathlib import Path
import gc
import hashlib
import json
import os
import random
import shutil
import time
import torch
from .graph_canonical import canonical_graph_json
from .image_data import atomic_json
from .latent_graph_lm import GraphSampleError, LatentGraphLM
from .latent_graph_reporting import render_semantic_graphs
from .pretraining_pilot import PilotNotifications, ram_snapshot
from .relational_autoencoder import RelationalFeatureAutoencoder, contracts_equal, load_reset_checkpoint, save_reset_checkpoint
from .relational_data import controlled_reset_suite, prepare_reset_selection, reset_vocabulary, supervised_records
from .relational_diagnostics import feature_information_diagnostic, workload_benchmark
from .relational_evaluation import actual_predictions, actual_input_controls, decoder_interventions, family_interval, feature_for, supplied_reconstruction
from .relational_features import NativeFeatureContract
from .relational_optimization import joint_update, make_optimizer, warmstart_update
from .relational_reporting import write_reset_report
from .schema import SceneGraph


class CycleBudgetExceeded(RuntimeError):
    pass


class CycleBudget:
    def __init__(self, output: Path, limits: dict[str,int]):
        self.path=output/'budget.json';self.limits=limits
        saved=json.loads(self.path.read_text()) if self.path.exists() else {'used_seconds':{name:0. for name in limits}}
        if saved.get('limits',limits)!=limits:raise ValueError('Existing cycle budget limits changed')
        self.used=saved['used_seconds'];self.phase=None;self.last=time.monotonic()

    def activate(self, phase: str) -> None:
        self.tick();self.phase=phase;self.last=time.monotonic();self.tick()

    def tick(self, enforce: bool = True) -> None:
        now=time.monotonic()
        if self.phase:self.used[self.phase]+=now-self.last
        self.last=now
        atomic_json(self.path,{'limits':self.limits,'used_seconds':self.used,
            'active_phase':self.phase,'maximum_total_seconds':sum(self.limits.values()),
            'scope':'Conservative wall time while each active process phase owns the GPU, including CPU/IO waits. Earlier separately launched feature-cache wall time is charged to diagnostics. Offline coding and stopped-process time are not charged.'})
        if enforce and self.phase and self.used[self.phase]>self.limits[self.phase]:
            raise CycleBudgetExceeded(f'{self.phase} exhausted its explicit budget')

    def remaining(self, phase: str) -> float:
        self.tick();return max(0.,self.limits[phase]-self.used[phase])


def swapout_gib() -> float:
    values={line.split()[0]:int(line.split()[1]) for line in Path('/proc/vmstat').read_text().splitlines()}
    return values['pswpout']*os.sysconf('SC_PAGE_SIZE')/2**30


def memory_guard(settings: dict) -> None:
    state=ram_snapshot()
    path=Path(settings['output_dir'])/'memory_baseline.json'
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    current_out=swapout_gib()
    if not path.exists():
        atomic_json(path,{'boot_id':boot,'initial_swap_used_gib':state['swap_used_gib'],'initial_swapout_gib':current_out,
            'scope':'Cold pre-existing swapped pages remain reported. Guard new swap growth AND cumulative new page-outs; no global swapoff or hidden zeroing.'})
    baseline=json.loads(path.read_text())
    if baseline['boot_id']!=boot:
        raise RuntimeError('Memory baseline belongs to an earlier boot; retain it and establish an explicit new-boot continuation')
    growth=max(0.,state['swap_used_gib']-baseline['initial_swap_used_gib'])
    pageouts=max(0.,current_out-baseline['initial_swapout_gib'])
    state.update(swap_growth_gib=growth,new_swapout_gib=pageouts)
    if state['available_ram_gib']<settings['minimum_available_ram_gib'] or max(growth,pageouts)>settings['maximum_new_swap_gib']:
        raise RuntimeError(f'GB10 memory guard stopped before next complete graph: {state}')


def component_state(state: dict, arm: str, purpose: str) -> dict:
    name=f'{arm}_{purpose}'
    return {key:value for key,value in state.items() if key.startswith(f'readouts.{name}.')
        or key.endswith(f'.a.{name}') or key.endswith(f'.b.{name}')}


def restore_component(model: RelationalFeatureAutoencoder, checkpoint: Path, arm: str, purpose: str) -> None:
    payload=torch.load(checkpoint,weights_only=True,map_location='cpu')
    if any(payload.get(key)!=value for key,value in model.checkpoint_identity().items()):
        raise ValueError('Component warmstart feature/schema/architecture/ontology contract differs')
    state=model.learned_state();state.update(component_state(payload['learned'],arm,purpose));model.load_learned_state(state)


@torch.no_grad()
def training_statistics(model: RelationalFeatureAutoencoder, rows: list[dict], output: Path) -> None:
    unique={row['provenance']['image_sha256']:row for row in rows}
    sums={};squares={};count=0
    for row in unique.values():
        record=feature_for(row,output,model.contract);count+=1
        for arm in ['pooled','spatial']:
            values=record.values(arm).double()
            if arm not in sums:sums[arm]=torch.zeros_like(values);squares[arm]=torch.zeros(len(model.contract.levels),1,1,dtype=torch.float64)
            sums[arm]+=values;squares[arm]+=values.square().mean((1,2),keepdim=True)
    for arm in sums:
        mean=sums[arm]/count;variance=(squares[arm]/count-mean.square().mean((1,2),keepdim=True)).clamp_min(1e-6)
        model.set_statistics(arm,mean.to(model.controller.device).float(),variance.to(model.controller.device).float())
    atomic_json(output/'statistics_scope.json',{'training_images':count,'training_source_records':len(rows),
        'scope':'Fixed native raw target means/feature-level variances fit only on selected TRAIN image bytes. No validation/final fitting, no target backbone updates.'})


@torch.no_grad()
def parser_validation(model: RelationalFeatureAutoencoder, rows: list[dict], output: Path, arm: str) -> dict:
    losses=[]
    for row in rows:
        loss=model.supervised_parser_loss(feature_for(row,output,model.contract),SceneGraph.model_validate(row['graph']),arm)
        losses.append(float(loss))
    return {'sequence_cross_entropy':sum(losses)/len(losses),'metric':'partial-positive sequence cross-entropy, not graph fidelity','records':len(rows)}


def selection_score(metrics: dict) -> float:
    return metrics['sequence_cross_entropy'] if 'sequence_cross_entropy' in metrics else metrics['normalized_mse']


def _notify_predictions(notifier: PilotNotifications, records: list[dict], destination: Path, title: str) -> None:
    valid=[row for row in records if row.get('status')=='valid_complete_graph' and Path(row['image_path']).exists()]
    if not valid:
        notifier.send(title+': no complete valid graphs; failures retained. No tagger substitution.')
        return
    chosen=[];seen=set()
    for row in valid:
        if row['family'] not in seen:chosen.append(row);seen.add(row['family'])
        if len(chosen)==3:break
    render_semantic_graphs(chosen,destination,title,'Actual relational predictions. Complete graphs in JSON/HTML; unverified natural facts remain partial.')
    notifier.send(title,photo=destination)


def fit_component(model: RelationalFeatureAutoencoder, train_rows: list[dict], dev_rows: list[dict],
                   output: Path, arm: str, purpose: str, settings: dict,
                   budget: CycleBudget, notifier: PilotNotifications) -> dict:
    directory=output/'warmstarts';directory.mkdir(exist_ok=True)
    name=f'{arm}_{purpose}';done=directory/f'{name}_completed.json';best=directory/f'{name}_best.pt'
    if done.exists():
        restore_component(model,best,arm,purpose)
        return json.loads(done.read_text())
    last_path=directory/f'{name}_last.pt'
    if last_path.exists():
        previous=torch.load(last_path,weights_only=True,map_location='cpu')['stage']
        if previous.get('epoch')!=1 or 'initial' not in previous:
            raise ValueError('Retained warmstart checkpoint lacks completed-epoch recovery metadata')
        selected=int(selection_score(previous['final'])<selection_score(previous['initial']))
        if selected:shutil.copyfile(last_path,best)
        restore_component(model,best,arm,purpose)
        result={'component':name,'initial':previous['initial'],'last':previous['final'],'selected_epoch':selected,
            'seconds':previous['seconds'],'complete_training_records':previous['records'],
            'recovered_completed_epoch':True,'matching_budget':'Same completed full epoch; no interrupted optimizer state reused.'}
        atomic_json(done,result);return result
    memory_guard(settings)
    initial=(parser_validation(model,dev_rows,output,arm) if purpose=='parser'
        else supplied_reconstruction(model,dev_rows,output,arm,purpose))
    save_reset_checkpoint(best,model,{'component':name,'epoch':0,'metric':selection_score(initial)})
    optimizer=make_optimizer(model,arm,purpose,settings['learning_rate'],settings['head_learning_rate'])
    order=list(train_rows);random.Random(settings['seed']).shuffle(order)
    tokenizer=model.controller.processor.tokenizer
    ordered=[]
    for offset in range(0,len(order),64):
        ordered.extend(sorted(order[offset:offset+64],key=lambda row:len(tokenizer.encode(canonical_graph_json(SceneGraph.model_validate(row['graph']))))))
    started=time.monotonic();last=0.;total=0.
    notifier.send(f'GraphBind warmstart {name}: one complete epoch over {len(ordered)} original partial source records. Full graph inventories retained. Initial dev metric {selection_score(initial):.5f}.')
    for index,row in enumerate(ordered):
        budget.tick();memory_guard(settings)
        metric=warmstart_update(model,feature_for(row,output,model.contract),SceneGraph.model_validate(row['graph']),arm,purpose,optimizer)
        total+=metric['loss'];done_count=index+1
        if time.monotonic()-last>60 or done_count==len(order):
            elapsed=time.monotonic()-started
            state={'stage':'warmstart','component':name,'completed_records':done_count,'records':len(order),
                'mean_loss':total/done_count,'eta_seconds':(len(order)-done_count)*elapsed/done_count,
                'seconds':elapsed,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,**ram_snapshot()}
            atomic_json(output/'state.json',state)
            write_reset_report(output)
            with (output/'training_metrics.jsonl').open('a') as handle:handle.write(json.dumps(state)+'\n')
            notifier.send(f'GraphBind {name}: {done_count}/{len(order)}, loss {total/done_count:.5f}, ETA {state["eta_seconds"]/3600:.2f} h; peak {state["peak_allocated_gib"]:.2f} GiB, RAM available {state["available_ram_gib"]:.1f} GiB, swap {state["swap_used_gib"]:.2f} GiB.');last=time.monotonic()
    final=(parser_validation(model,dev_rows,output,arm) if purpose=='parser'
        else supplied_reconstruction(model,dev_rows,output,arm,purpose))
    save_reset_checkpoint(last_path,model,{'component':name,'epoch':1,'metric':selection_score(final),
        'initial':initial,'final':final,'seconds':time.monotonic()-started,'records':len(order)},{name:optimizer})
    selected=0
    if selection_score(final)<selection_score(initial):
        selected=1;save_reset_checkpoint(best,model,{'component':name,'epoch':1,'metric':selection_score(final)},{name:optimizer})
    restore_component(model,best,arm,purpose)
    result={'component':name,'initial':initial,'last':final,'selected_epoch':selected,'seconds':time.monotonic()-started,
        'complete_training_records':len(order),'matching_budget':'Same full epoch, order, images and feature contract across arms; independent adapters/readouts.'}
    atomic_json(done,result);budget.tick();write_reset_report(output)
    return result


def _pilot_gate(before: dict, after: dict) -> bool:
    before_ids={r['id'] for r in before['records'] if r['status']=='valid_complete_graph'}
    after_ids={r['id'] for r in after['records'] if r['status']=='valid_complete_graph'}
    before_direction=before.get('semantic_counts',before.get('counts',{}))
    after_direction=after.get('semantic_counts',after.get('counts',{}))
    direction_preserved=(not before_direction.get('supplied_directional_edges',0) or
        after_direction.get('matched_directional_edges_without_reverse',0)>=before_direction.get('matched_directional_edges_without_reverse',0))
    return (before_ids==after_ids and after['failed']<=before['failed'] and after['valid']>0 and
        direction_preserved and
        before['fve_valid_graphs_only'] is not None and after['fve_valid_graphs_only'] is not None and
        after['fve_valid_graphs_only']>before['fve_valid_graphs_only'] and
        after.get('semantic_positive_edge_coverage',after['positive_edge_coverage'])>=before.get('semantic_positive_edge_coverage',before['positive_edge_coverage']) and
        after.get('semantic_positive_edge_coverage',after['positive_edge_coverage'])>0 and
        after['mean_edges']<=max(2*before['mean_edges'],before['mean_edges']+1) and
        after['mean_nodes']<=max(2*before['mean_nodes'],before['mean_nodes']+1))


def run_reset_cycle(settings: dict) -> dict:
    if settings['automatic_scaling'] or settings['new_paid_annotations']:
        raise ValueError('This bounded research cycle never enables corpus scaling or new paid annotation requests')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed']);random.seed(settings['seed'])
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
    output=Path(settings['output_dir']);output.mkdir(parents=True,exist_ok=True)
    budget=CycleBudget(output,settings['budget_seconds'])
    recipe_hash=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    root=Path(__file__).resolve().parents[1]
    source_hash=hashlib.sha256()
    for directory in ['graphbind','experiments']:
        for path in sorted((root/directory).glob('*.py')):
            source_hash.update(str(path.relative_to(root)).encode());source_hash.update(path.read_bytes())
    source_checksum=source_hash.hexdigest()
    if (output/'run_identity.json').exists():
        if json.loads((output/'run_identity.json').read_text())['recipe_hash']!=recipe_hash:
            raise ValueError('Research recipe changed; current run must retain its original configuration')
        if json.loads((output/'run_identity.json').read_text())['source_checksum']!=source_checksum:
            raise ValueError('Executed research source changed; resume only with the archived source')
    else:atomic_json(output/'run_identity.json',{'recipe_hash':recipe_hash,'settings':settings,'source_checksum':source_checksum})
    notifier=PilotNotifications(output,settings['telegram'])
    controller=None
    try:
        if (output/'cycle_result.json').exists() and json.loads((output/'cycle_result.json').read_text()).get('status')=='completed':
            return json.loads((output/'cycle_result.json').read_text())
        atomic_json(output/'state.json',{'stage':'initializing','automatic_scaling':False})
        write_reset_report(output)
        selection=prepare_reset_selection(settings);controlled=controlled_reset_suite(settings)
        cache_state=json.loads((output/'cache_state.json').read_text())
        if cache_state['stage']!='completed':raise RuntimeError('Separate full frozen-feature cache must complete before optimizer training')
        if not (output/'cache_budget_charged.json').exists():
            budget.used['diagnostics']+=cache_state['seconds'];atomic_json(output/'cache_budget_charged.json',{'charged_seconds':cache_state['seconds']})
        if (output/'diagnostic_runtime.json').exists() and not (output/'diagnostic_budget_charged.json').exists():
            seconds=json.loads((output/'diagnostic_runtime.json').read_text())['seconds']
            seconds+=sum(json.loads(path.read_text())['seconds'] for path in (output/'failures').glob('*diagnostic_runtime.json'))
            budget.used['diagnostics']+=seconds;atomic_json(output/'diagnostic_budget_charged.json',{'charged_seconds':seconds})
        if not (output/'native_budget_charged.json').exists():
            seconds=sum(json.loads((output/name).read_text()).get('seconds_total',json.loads((output/name).read_text()).get('seconds',0.))
                for name in ['native_preflight.json','native_stochastic_resume.json','native_capacity.json'] if (output/name).exists())
            if (output/'initialization_preview_invalidated.json').exists():seconds+=900.
            budget.used['diagnostics']+=seconds;atomic_json(output/'native_budget_charged.json',{'charged_seconds':seconds,
                'scope':'Native checks plus conservative900-second reservation for the interrupted capped initialization preview.'})
        budget.activate('diagnostics');memory_guard(settings)
        for name in ['native_preflight.json','native_stochastic_resume.json','native_capacity.json','native_token_grammar.json']:
            if not (output/name).exists() or json.loads((output/name).read_text())['status']!='passed':
                raise RuntimeError(f'Required native integration check has not passed: {name}')
        contract=NativeFeatureContract()
        if not (output/'feature_information_diagnostic.json').exists():
            feature_information_diagnostic(controlled,output,contract,settings['seed'])
        controller=LatentGraphLM(settings['model_id'],settings['revision'],local_model_path=settings['local_model_path'],max_pixels=contract.image_side**2)
        model=RelationalFeatureAutoencoder(controller,reset_vocabulary(settings),contract,settings['adapter_rank'],settings['context_limit'])
        if not contracts_equal(json.loads((output/'native_preflight.json').read_text())['contract'],model.checkpoint_identity()):
            raise ValueError('Native preflight feature/ontology/grammar contract differs from the executed model')
        if settings['gradient_checkpointing']:model.enable_checkpointing()
        def observe_generation(progress: dict) -> None:
            budget.tick();memory_guard(settings)
            atomic_json(output/'generation_progress.json',progress)
        controller.progress_callback=observe_generation
        benchmark_path=output/'workload_benchmark.json'
        benchmark=(json.loads(benchmark_path.read_text()) if benchmark_path.exists() else
            workload_benchmark(model,selection['splits']['train'],selection['families']['train'],output,settings))
        if benchmark.get('gradient_checkpointing')!=settings['gradient_checkpointing']:
            raise ValueError('Throughput benchmark did not use the executed checkpointing policy')
        if benchmark['peak_allocated_gib']>torch.cuda.get_device_properties(0).total_memory/2**30-settings['minimum_available_ram_gib']-5:
            raise RuntimeError('Full-graph native benchmark violates reserved GB10 memory headroom')
        selected=benchmark['selected_families']
        if selected is None:raise CycleBudgetExceeded('Neither 8192,4096 nor2048 matched-family warmstart fits the native measured budget')
        included=set(selection['families']['train'][:selected])
        train_rows=[row for row in selection['splits']['train'] if row['source_group'] in included]
        supervised,unlabeled=supervised_records(train_rows)
        dev,_=supervised_records(selection['splits']['dev']);calibration=dev[:min(32,len(dev))]
        atomic_json(output/'supervision_admission.json',{'supervised_records':len(supervised),'retained_unlabeled_records':unlabeled,
            'scope':'Only zero-fact annotations leave supervised warmstarts. Unknown-labeled and isolated objects remain supervised nodes. All original records/pixels/families remain retained; missing labels do not assert empty scenes.'})
        atomic_json(output/'selected_cohort.json',{'train_families':selected,'train_records':len(train_rows),
            'development_records':len(dev),'final_records':len(selection['splits']['final']),
            'original_source_graphs_retained':True,'benchmark_selection':benchmark['estimates'][str(selected)]})
        continuation=(output/'continuation.json').exists()
        if continuation:
            notifier.send(f'GraphBind continuation: same {selected} TRAIN families, five completed warmstarts retained. '
                'The original throughput estimate was too optimistic. Repeating only the unsaved spatial-parser epoch '
                'is estimated at3.5-3.8 h from the completed pooled epoch. All prior time remains charged; '
                'phase allocation is now1/16/5/2 h within the original24 h. Both-arm actual predictions precede joint training.')
        else:notifier.send(f'GraphBind measured cohort: {selected} TRAIN families, {len(supervised)} positive source records; '
            f'{len(unlabeled)} zero-fact annotations retained as unlabeled, never empty-scene negatives. '
            f'Warmstart estimate including headroom: {benchmark["estimates"][str(selected)]["predicted_with_25_percent_headroom"]/3600:.2f} h. '
            f'Native full-graph peak {benchmark["peak_allocated_gib"]:.2f} GiB. Total research GPU budget remains24 h; no scaling or new paid annotations.')
        training_statistics(model,train_rows,output)
        if not (output/'original_pretrained_initialization.pt').exists():
            save_reset_checkpoint(output/'original_pretrained_initialization.pt',model,{'stage':'fresh_pretrained_initialization'})
        budget.activate('warmstart');results={}
        for purpose in ['graph','bag','parser']:
            for arm in ['pooled','spatial']:
                results[f'{arm}_{purpose}']=fit_component(model,supervised,calibration,output,arm,purpose,settings,budget,notifier)
        for arm in ['pooled','spatial']:model.snapshot_reference(arm)
        if not (output/'supervised_initialization.pt').exists():
            save_reset_checkpoint(output/'supervised_initialization.pt',model,{'stage':'completed_supervised_initialization'})
        budget.activate('joint')
        interventions={arm:{'controlled':decoder_interventions(model,controlled['dev'][:12],output,arm),
            'natural_partial':decoder_interventions(model,calibration[:8],output,arm)} for arm in ['pooled','spatial']}
        atomic_json(output/'decoder_interventions.json',interventions)
        before={};controlled_before={}
        for arm in ['pooled','spatial']:
            before[arm]=actual_predictions(model,calibration[:12],output,arm,output/'before_joint'/arm,settings['generation_token_budget'])
            controlled_before[arm]=actual_predictions(model,controlled['dev'][:8],output,arm,output/'before_joint_controlled'/arm,settings['generation_token_budget'])
            _notify_predictions(notifier,before[arm]['records'],output/f'before_joint_{arm}.png',f'Before joint training: actual {arm} relational graphs')
        if settings['telegram']:
            receipts=[json.loads(line) for line in (output/'telegram_receipts.jsonl').read_text().splitlines()]
            if not receipts or receipts[-1].get('ok') is not True:
                raise RuntimeError('Actual prediction delivery failed; joint training has not been launched')
        budget.activate('joint');joint_results={}
        for arm in ['pooled','spatial']:
            completion=output/f'joint_{arm}_completed.json'
            if completion.exists():
                joint_results[arm]=json.loads(completion.read_text());restore_component(model,output/f'selected_{arm}.pt',arm,'parser');restore_component(model,output/f'selected_{arm}.pt',arm,'graph');continue
            actor=make_optimizer(model,arm,'parser',settings['joint_learning_rate'])
            decoder=make_optimizer(model,arm,'graph',settings['joint_learning_rate'])
            unique={row['source_group']:row for row in selection['splits']['joint']}
            rows=list(unique.values())[:settings['joint_updates_per_arm']]
            metrics=[];failures=0;started=time.monotonic()
            joint_path=output/f'joint_{arm}_last.pt'
            if joint_path.exists():
                previous=load_reset_checkpoint(joint_path,model,{'parser':actor,'graph':decoder},restore_rng=True)
                if previous.get('stage')!='completed_bounded_joint_pass':
                    raise ValueError('Only a completed joint pass may resume')
                metrics=previous['metrics'];failures=previous['invalid_groups'];rows=[]
            arm_allowance=.8*budget.remaining('joint')/(2 if arm=='pooled' else 1)
            longest=0.
            for index,row in enumerate(rows):
                budget.tick();memory_guard(settings)
                if index and time.monotonic()-started+1.5*longest>arm_allowance:break
                update_started=time.monotonic()
                try:
                    metric=joint_update(model,feature_for(row,output,contract),arm,actor,decoder,
                        settings['independent_samples'],settings['reference_kl_weight'],settings['temperature'],settings['generation_token_budget'],
                        output/'failures'/f'joint_{arm}_{index}.json')
                    graphs=metric.pop('graphs');atomic_json(output/'joint_graphs'/f'{arm}_{index}.json',{'id':row['id'],'graphs':graphs})
                    metrics.append(metric)
                except GraphSampleError:
                    failures+=1
                longest=max(longest,time.monotonic()-update_started)
                state={'stage':'joint','arm':arm,'attempted_images':index+1,'images':len(rows),'successful_updates':len(metrics),
                    'invalid_groups':failures,'eta_seconds':(len(rows)-index-1)*(time.monotonic()-started)/(index+1),
                    'graph_supervision':False,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,**ram_snapshot()}
                atomic_json(output/'state.json',state)
                with (output/'training_metrics.jsonl').open('a') as handle:handle.write(json.dumps({**state,'metric':metrics[-1] if metrics else None})+'\n')
                notifier.send(f'GraphBind joint {arm}: {index+1}/{len(rows)}, valid updates {len(metrics)}, failed independent groups {failures}, ETA {state["eta_seconds"]/3600:.2f} h. MSE + sequence KL only; all four complete sampled graphs retained.')
                if index>=15 and failures/(index+1)>.25:break
            if not joint_path.exists():
                save_reset_checkpoint(joint_path,model,{'stage':'completed_bounded_joint_pass','arm':arm,'updates':len(metrics),
                    'metrics':metrics,'invalid_groups':failures}, {'parser':actor,'graph':decoder})
            after=actual_predictions(model,calibration[:12],output,arm,output/'after_joint'/arm,settings['generation_token_budget'])
            controlled_after=actual_predictions(model,controlled['dev'][:8],output,arm,output/'after_joint_controlled'/arm,settings['generation_token_budget'])
            before_f1=controlled_before[arm].get('controlled_scoped_metrics',{}).get('f1') or 0.
            after_f1=controlled_after.get('controlled_scoped_metrics',{}).get('f1') or 0.
            keep=_pilot_gate(before[arm],after) and after_f1>=before_f1 and failures==0
            if not keep:
                restore_component(model,output/'supervised_initialization.pt',arm,'parser');restore_component(model,output/'supervised_initialization.pt',arm,'graph')
            save_reset_checkpoint(output/f'selected_{arm}.pt',model,{'stage':'development_selected','joint_selected':keep})
            result={'updates':len(metrics),'attempted_images':len(metrics)+failures,'invalid_groups':failures,
                'joint_selected':keep,'before':before[arm],'after':after,'metrics':metrics,
                'controlled_before':controlled_before[arm],'controlled_after':controlled_after}
            atomic_json(completion,result);joint_results[arm]=result;write_reset_report(output)
        budget.activate('evaluation');final={}
        for arm in ['pooled','spatial']:
            selected_state=model.learned_state()
            restore_component(model,output/'supervised_initialization.pt',arm,'graph')
            oracle={scope:supplied_reconstruction(model,selection['splits']['final'],output,arm,scope) for scope in ['graph','bag']}
            differences=[{'family':full['family'],'improvement':bag['error']-full['error'],'baseline':full['baseline']}
                for full,bag in zip(oracle['graph']['records'],oracle['bag']['records'])]
            oracle['full_graph_advantage_interval']=family_interval(differences,'improvement','baseline',settings['seed'])
            atomic_json(output/f'final_oracle_{arm}.json',oracle)
            model.load_learned_state(selected_state);del selected_state
            final[arm]=actual_predictions(model,selection['splits']['final'],output,arm,output/'final_predictions'/arm,settings['generation_token_budget'])
            final[f'{arm}_controlled']=actual_predictions(model,controlled['test'],output,arm,output/'final_controlled'/arm,settings['generation_token_budget'])
            control_rows=[];seen=set()
            for row in selection['splits']['final']:
                if row['source_group'] not in seen:control_rows.append(row);seen.add(row['source_group'])
                if len(control_rows)==4:break
            final[f'{arm}_input_controls']=actual_input_controls(model,control_rows,output,arm,output/'final_input_controls'/arm,settings['generation_token_budget'])
            _notify_predictions(notifier,final[arm]['records'],output/f'final_{arm}.png',f'Completed research cycle: actual {arm} relational predictions')
        report={'status':'completed','selected_training_families':selected,'warmstarts':results,'joint':joint_results,
            'final':final,'feature_diagnostic':json.loads((output/'feature_information_diagnostic.json').read_text()),
            'automatic_scaling':False,'new_paid_annotations':False,'full_relational_success':'not established by partial natural annotations',
            'scope':'Separate reconstruction, relational contribution and graph-fidelity evidence. A completed pilot is not automatically a scientifically successful model.'}
        atomic_json(output/'cycle_result.json',report);atomic_json(output/'state.json',{'stage':'completed','automatic_scaling':False})
        write_reset_report(output)
        notifier.send('GraphBind relational reset cycle COMPLETE; ETA0. Full relational graphs, same frozen native feature targets, both arms and all failed diagnostics retained. Final metrics are in cycle_result.json. No scaling or paid annotations enabled.')
        return report
    except BaseException as error:
        if controller is not None and controller.last_generation:
            retained=controller.last_generation
            atomic_json(output/'failures'/'interrupted_generation.json',{'error_type':type(error).__name__,
                'error':str(error),'raw_text':retained.get('text'),'generated_tokens':len(retained.get('tokens',[])),
                'accepted_as_complete_graph':False,
                'scope':'Interrupted raw generation is retained as a visible failure; no incomplete graph enters reconstruction.'})
        state={'stage':'budget_limited' if isinstance(error,CycleBudgetExceeded) else
            ('interrupted' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'failed'),
            'error_type':type(error).__name__,'error':str(error),'automatic_scaling':False,'new_paid_annotations':False}
        atomic_json(output/'failure.json',state);atomic_json(output/'state.json',state)
        write_reset_report(output)
        notifier.send(f'GraphBind relational reset STOPPED: {state}. Completed component checkpoints and all failures retained. This is not evidence of impossibility.')
        raise
    finally:
        try:budget.tick(enforce=False)
        finally:notifier.close()

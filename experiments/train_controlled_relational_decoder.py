from collections import defaultdict
from pathlib import Path
import hashlib
import json
import os
import random
import time
import torch
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.latent_graph_reporting import render_semantic_graphs
from graphbind.pretraining_pilot import PilotNotifications, ram_snapshot
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder, load_reset_checkpoint, save_reset_checkpoint
from graphbind.relational_data import reset_vocabulary
from graphbind.relational_evaluation import decoder_interventions, family_interval, feature_for, supplied_reconstruction
from graphbind.relational_features import NativeFeatureContract
from graphbind.relational_optimization import make_optimizer, warmstart_update
from graphbind.relational_training import CycleBudget, memory_guard, training_statistics
from graphbind.schema import SceneGraph


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/relational_reset.json'
DESTINATION=Path('/home/boni/projects/graphbind/runs/controlled_relational_decoder_20261106_v31')


@torch.no_grad()
def controlled_metrics(model: RelationalFeatureAutoencoder, rows: list[dict], output: Path, arm: str) -> dict:
    model.eval()
    graph=supplied_reconstruction(model,rows,output,arm,'graph')
    bag=supplied_reconstruction(model,rows,output,arm,'bag')
    differences=[{'family':a['family'],'kind':row['kind'],'delta':b['error']-a['error'],'baseline':a['baseline']}
        for a,b,row in zip(graph['records'],bag['records'],rows)]
    grouped=defaultdict(list)
    for row in rows:grouped[row['source_group']].append(row)
    pairs=[];max_bag_difference=0.
    for family,variants in grouped.items():
        if len(variants)!=2:raise ValueError('Controlled family must contain both full variants')
        graphs=[SceneGraph.model_validate(row['graph']) for row in variants]
        if canonical_graph_json(graphs[0],False)!=canonical_graph_json(graphs[1],False):
            raise ValueError('Paired scene inventories differ; cannot isolate relational information')
        if canonical_graph_json(graphs[0])==canonical_graph_json(graphs[1]):
            raise ValueError('Controlled full graph failed to distinguish renderer variants')
        full=[model.reconstruct(value,arm,'graph') for value in graphs]
        bags=[model.reconstruct(value,arm,'bag') for value in graphs]
        max_bag_difference=max(max_bag_difference,float((bags[0]-bags[1]).abs().max()))
        for i,row in enumerate(variants):
            target=feature_for(row,output,model.contract).values(arm).to(model.controller.device).clone()
            correct=float(model.normalized_mse(full[i],target,arm))
            wrong=float(model.normalized_mse(full[1-i],target,arm))
            baseline=float(model.normalized_mse(getattr(model,f'{arm}_mean'),target,arm))
            pairs.append({'id':row['id'],'family':family,'kind':row['kind'],'correct_error':correct,'wrong_variant_error':wrong,
                'delta':wrong-correct,'baseline':baseline,'correct':1. if correct<wrong else (.5 if correct==wrong else 0.),'total':1})
    if max_bag_difference!=0:raise ValueError('Bag control changed under equal object/attribute inventory')
    example=SceneGraph.model_validate(rows[0]['graph']);restored=SceneGraph.model_validate_json(example.model_dump_json())
    names={node.id:f'arbitrary_{index}' for index,node in enumerate(reversed(example.nodes))}
    renamed=example.model_copy(update={'nodes':[n.model_copy(update={'id':names[n.id]}) for n in reversed(example.nodes)],
        'edges':[e.model_copy(update={'source':names[e.source],'target':names[e.target]}) for e in reversed(example.edges)]})
    base=model.reconstruct(example,arm)
    invariance=max(float((base-model.reconstruct(value,arm)).abs().max()) for value in [restored,renamed])
    if invariance!=0:raise ValueError('Controlled decoder lost strict JSON/ID/permutation invariance')
    return {'graph':graph,'bag':bag,
        'full_graph_advantage':family_interval(differences,'delta','baseline',20261104),
        'paired_variant_advantage':family_interval(pairs,'delta','baseline',20261104),
        'paired_variant_discrimination':family_interval(pairs,'correct','total',20261104),
        'per_kind_discrimination':{kind:family_interval([v for v in pairs if v['kind']==kind],'correct','total',20261104)
            for kind in ['spatial','attribute_binding','individual_binding']},
        'per_kind_graph_advantage':{kind:family_interval([v for v in differences if v['kind']==kind],'delta','baseline',20261104)
            for kind in ['spatial','attribute_binding','individual_binding']},
        'bag_variant_embedding_max_difference':max_bag_difference,'pairs':pairs,
        'json_id_permutation_max_difference':invariance,
        'interventions':decoder_interventions(model,rows,output,arm),
        'scope':'Supplied exact controlled graphs, held-out development rendering families. No parser predictions, natural-image transfer claim or final-family evaluation.'}


def train(settings: dict) -> dict:
    if DESTINATION.exists():raise FileExistsError('Retain prior controlled decoder experiments; choose a new destination')
    DESTINATION.mkdir(parents=True);source=Path(settings['output_dir']);started=time.monotonic()
    budget=CycleBudget(source,settings['budget_seconds']);budget.activate('diagnostics')
    notifier=PilotNotifications(DESTINATION,settings['telegram'])
    guard={**settings,'output_dir':str(DESTINATION)}
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
    try:
        memory_guard(guard)
        (DESTINATION/'native_features').symlink_to((source/'native_features').resolve(),target_is_directory=True)
        manifest=json.loads((source/'controlled/manifest.json').read_text())
        train_rows=manifest['splits']['train'];dev=manifest['splits']['dev']
        train_families={r['source_group'] for r in train_rows};dev_families={r['source_group'] for r in dev}
        if train_families&dev_families:raise ValueError('Controlled training/development family overlap')
        if {r['provenance']['image_sha256'] for r in train_rows}&{r['provenance']['image_sha256'] for r in dev}:
            raise ValueError('Controlled training/development image-byte overlap')
        grouped=defaultdict(list)
        for row in train_rows+dev:grouped[row['source_group']].append(SceneGraph.model_validate(row['graph']))
        for pair in grouped.values():
            if len(pair)!=2 or canonical_graph_json(pair[0],False)!=canonical_graph_json(pair[1],False) or canonical_graph_json(pair[0])==canonical_graph_json(pair[1]):
                raise ValueError('Controlled pair must preserve its inventory and change its full relational graph')
        controller=LatentGraphLM(settings['model_id'],settings['revision'],local_model_path=settings['local_model_path'],max_pixels=384**2)
        model=RelationalFeatureAutoencoder(controller,reset_vocabulary(settings),NativeFeatureContract(),settings['adapter_rank'],settings['context_limit'])
        checkpoint=source/'supervised_initialization.pt'
        load_reset_checkpoint(checkpoint,model,restore_rng=False)
        parser_before={key:value for key,value in model.learned_state().items()
            if any(key.endswith(f'.{kind}.{arm}_{name}') for kind in ['a','b'] for arm in ['pooled','spatial'] for name in ['parser','reference'])}
        training_statistics(model,train_rows,DESTINATION)
        save_reset_checkpoint(DESTINATION/'initial.pt',model,{'stage':'controlled_train_only_recentered_initialization'})
        atomic_json(DESTINATION/'provenance.json',{'source_checkpoint':str(checkpoint),
            'source_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'snapshot_root':str(ROOT),
            'manifest_sha256':hashlib.sha256((source/'controlled/manifest.json').read_bytes()).hexdigest(),
            'train_families':len(train_families),'development_families':len(dev_families),
            'unique_train_graph_codes':len({canonical_graph_json(SceneGraph.model_validate(row['graph'])) for row in train_rows}),
            'unique_development_graph_codes':len({canonical_graph_json(SceneGraph.model_validate(row['graph'])) for row in dev}),
            'generalization_scope':'New rendering families/backgrounds/offsets within the same three templates. Graph codes are shared across TRAIN/DEV; not compositional or unseen-topology generalization.',
            'parser_frozen':True,'source_checkpoint_untouched':True,'final_families_evaluated':False,
            'target_statistics':'Fixed controlled TRAIN-only mean/level variance; newly centered heads. Not directly comparable normalized MSE units to natural-image warmstarts.',
            'objective':'Same raw frozen Qwen feature package reconstructed through full graph versus independent bag; both feature arms, one equal complete TRAIN epoch per component.'})
        examples=[];seen=set()
        for row in train_rows:
            if row['kind'] not in seen:
                examples.append({'id':row['id'],'image_path':row['image_path'],'prediction':row['graph']});seen.add(row['kind'])
        picture=DESTINATION/'supplied_training_examples.png'
        render_semantic_graphs(examples,picture,'SUPPLIED controlled TRAIN graphs: exact renderer annotations',
            'Not parser predictions. Controlled decoder-only study; exact scene rendering truth.')
        notifier.send('GraphBind controlled decoder study: supplied exact TRAIN examples before optimization. Parser stays frozen; full graph/bag and pooled/spatial receive matched complete epochs. All costs carry against original24h.',photo=picture)
        model.enable_checkpointing();timings=[]
        probes={}
        for row in train_rows:probes.setdefault(row['kind'],row)
        for arm in ['pooled','spatial']:
            for scope in ['graph','bag']:
                optimizer=make_optimizer(model,arm,scope,settings['learning_rate'],settings['head_learning_rate'])
                warmstart_update(model,feature_for(train_rows[0],DESTINATION,model.contract),SceneGraph.model_validate(train_rows[0]['graph']),arm,scope,optimizer)
                for kind,row in probes.items():
                    torch.cuda.synchronize();begin=time.monotonic()
                    metric=warmstart_update(model,feature_for(row,DESTINATION,model.contract),SceneGraph.model_validate(row['graph']),arm,scope,optimizer)
                    torch.cuda.synchronize()
                    if metric['gradient_norm']<=0:raise ValueError('Controlled native update produced no decoder gradient')
                    timings.append({'arm':arm,'scope':scope,'kind':kind,'seconds':time.monotonic()-begin,**metric})
        del optimizer
        load_reset_checkpoint(DESTINATION/'initial.pt',model,restore_rng=True)
        predicted=1.25*sum(v['seconds']*sum(row['kind']==v['kind'] for row in train_rows) for v in timings)+240
        budget.tick()
        remaining=budget.remaining('warmstart')
        atomic_json(DESTINATION/'benchmark.json',{'measurements':timings,'predicted_full_epoch_seconds_with_headroom':predicted,
            'remaining_original_warmstart_seconds':remaining,'benchmark_updates_discarded':True})
        if predicted>remaining:raise RuntimeError('Complete matched controlled epoch does not fit remaining original warmstart budget; no cohort/graph truncation')
        notifier.send(f'GraphBind measured controlled epoch estimate: {predicted/60:.1f}min with headroom, original warmstart remainder {remaining/60:.1f}min. All four matched components fit; benchmark weights discarded.')
        budget.activate('evaluation')
        initial={arm:controlled_metrics(model,dev,DESTINATION,arm) for arm in ['pooled','spatial']}
        atomic_json(DESTINATION/'initial_metrics.json',initial)
        budget.activate('warmstart');components={}
        for arm in ['pooled','spatial']:
            for scope in ['graph','bag']:
                model.base.model.language_model.train()
                optimizer=make_optimizer(model,arm,scope,settings['learning_rate'],settings['head_learning_rate'])
                order=list(train_rows);random.Random(settings['seed']).shuffle(order);begin=time.monotonic();losses=[]
                for index,row in enumerate(order):
                    budget.tick();memory_guard(guard)
                    metric=warmstart_update(model,feature_for(row,DESTINATION,model.contract),SceneGraph.model_validate(row['graph']),arm,scope,optimizer)
                    losses.append(metric['loss'])
                    if index%64==0 or index+1==len(order):
                        state={'stage':'controlled_decoder_training','component':f'{arm}_{scope}','completed':index+1,'total':len(order),
                            'mean_loss':sum(losses)/len(losses),'seconds':time.monotonic()-begin,
                            'eta_seconds':(len(order)-index-1)*(time.monotonic()-begin)/(index+1),
                            'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,**ram_snapshot()}
                        atomic_json(DESTINATION/'state.json',state)
                        notifier.send(f'GraphBind controlled {arm}/{scope}: {index+1}/{len(order)} complete graphs, MSE {state["mean_loss"]:.5f}, ETA {state["eta_seconds"]/60:.1f}min, peak {state["peak_allocated_gib"]:.2f}GiB; no parser updates.')
                duration=time.monotonic()-begin
                save_reset_checkpoint(DESTINATION/f'{arm}_{scope}_epoch1.pt',model,
                    {'stage':'completed_controlled_decoder_epoch','arm':arm,'scope':scope,'epoch':1,'records':len(order)},{f'{arm}_{scope}':optimizer})
                components[f'{arm}_{scope}']={'updates':len(order),'seconds':duration,'mean_loss':sum(losses)/len(losses)}
                atomic_json(DESTINATION/'completed_components.json',components)
        budget.activate('evaluation')
        final={arm:controlled_metrics(model,dev,DESTINATION,arm) for arm in ['pooled','spatial']}
        current=model.learned_state()
        if any(not torch.equal(value,current[key]) for key,value in parser_before.items()):
            raise ValueError('Controlled decoder experiment changed frozen parser/reference parameters')
        save_reset_checkpoint(DESTINATION/'completed_matched_epoch.pt',model,{'stage':'completed_controlled_matched_epoch','components':components})
        result={'status':'completed_controlled_decoder_study','seconds':time.monotonic()-started,'components':components,
            'initial':initial,'final':final,'parser_updates':0,'parser_and_reference_tensors_unchanged':True,
            'natural_image_training_updates':0,'final_families_evaluated':False,
            'scope':'One prespecified matched epoch, same controlled TRAIN families and fixed TRAIN-only statistics. Development families only; not an end-to-end autoencoder result, natural-image graph fidelity or a scaling gate.'}
        atomic_json(DESTINATION/'result.json',result);atomic_json(DESTINATION/'state.json',{'stage':'completed_controlled_decoder_study'})
        notifier.send('GraphBind controlled decoder study complete. Full-versus-bag relation advantage and paired variant discrimination with family CIs are retained; parser remained frozen. No natural/final data training, extra budget or scaling.')
        return result
    except BaseException as error:
        atomic_json(DESTINATION/'failure.json',{'error_type':type(error).__name__,'error':str(error)})
        notifier.send(f'GraphBind controlled decoder study stopped: {type(error).__name__}: {error}; prior evidence retained.')
        raise
    finally:
        budget.tick(enforce=False);notifier.close()


if __name__=='__main__':
    result=train(json.loads(CONFIG.read_text()))
    print(json.dumps({key:value for key,value in result.items() if key not in {'initial','final'}},indent=2))

from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import os
import random
import time
import torch
from graphbind.backbones import SigLIP2Backbone
from graphbind.config import ModelConfig
from graphbind.concept_autoencoder import DiscreteConceptAutoencoder, SemanticConcept
from graphbind.image_data import atomic_json, image_sha256
from graphbind.pretraining_pilot import PilotNotifications, ram_snapshot
from graphbind.schema import SceneGraph
from experiments.train_context_graph_decoder import source_rows

CONFIG = Path(__file__).resolve().parents[1] / 'configs/concept_autoencoder_pilot.json'


def catalogue(settings: dict, rows: list[dict]) -> tuple[list[SemanticConcept], torch.Tensor]:
    output = Path(settings['output_dir'])
    path = output / 'concept_catalogue.pt'
    signature = {'source_vocabulary': image_sha256(settings['source_vocabulary']),
        'selection': image_sha256(Path(settings['source_run']) / 'selection.json'),
        'attribute_support': settings['minimum_attribute_support'],
        'revision': 'dd658faac399427308559e2c3ac1e99cbe43845d'}
    if path.exists():
        payload = torch.load(path, weights_only=True)
        if payload['signature'] != signature:
            raise ValueError('Training-only concept lexicon changed; select a new run')
        return [SemanticConcept(c['label'], tuple(c['attributes'])) for c in payload['concepts']], payload['prototypes']
    source_vocab = json.loads(Path(settings['source_vocabulary']).read_text())
    classes = set(source_vocab['objects'][2:]) | {'unknow'}
    pairs = Counter((n.label, a) for row in rows for n in row['graph'].nodes for a in set(n.attributes))
    concepts = [SemanticConcept(label) for label in sorted(classes)]
    attributes = [SemanticConcept(label, (a,)) for (label, a), count in sorted(pairs.items())
        if count >= settings['minimum_attribute_support']]
    concepts.extend(attributes)
    semantics = torch.load(Path(settings['source_run']) / 'semantics.pt', weights_only=True)
    old_vocab = json.loads((Path(settings['source_run']) / 'vocabulary.json').read_text())
    locations = {name:i for i,name in enumerate(old_vocab['objects'])}
    base = torch.stack([semantics['objects'][locations[c.label]] for c in concepts if not c.attributes])
    backbone = SigLIP2Backbone(ModelConfig(backbone='siglip2', backbone_tuning='frozen',
        backbone_revision=signature['revision'])).cuda().eval()
    prompts = [f'a photo of a {c.attributes[0]} {c.label}' for c in attributes]
    extra = backbone.label_vectors(prompts, torch.device('cuda')).cpu() if prompts else base[:0]
    prototypes = torch.cat([base, extra])
    torch.save({'signature': signature, 'concepts': [{'label': c.label, 'attributes': list(c.attributes)} for c in concepts],
        'prototypes': prototypes, 'scope': 'Training-only category vocabulary and observed positive category/attribute pairs. Semantic presence concepts, not distinct physical-instance labels. No evaluation vocabulary fitting.'}, path)
    return concepts, prototypes


@torch.no_grad()
def metrics(model: DiscreteConceptAutoencoder, z: torch.Tensor, mean: torch.Tensor, rows: list[dict]) -> dict:
    selected = model.choose(model.scores(z), sample=False)
    reconstructed = model.decode_symbols(selected)
    controls = {name:model.decode_symbols(model.choose(model.scores(value),False))
        for name,value in {'mean_input':mean[None].expand_as(z),'zero_input':torch.zeros_like(z)}.items()}
    result = {}
    for source in ['gqa', 'paco', 'psg']:
        indices = [i for i,r in enumerate(rows) if r['source'] == source]
        y = z[indices]
        denominator = (y - mean).square().sum()
        wrong = indices[7:] + indices[:7]
        result[source] = {'images': len(indices),
            'actual_autoencoder_fve': 1 - float((reconstructed[indices] - y).square().sum() / denominator),
            'wrong_image_graph_fve': 1 - float((reconstructed[wrong] - y).square().sum() / denominator)}
        result[source].update({f'{name}_graph_fve':1-float((value[indices]-y).square().sum()/denominator)
            for name,value in controls.items()})
    result['overall'] = {'images':len(rows), 'actual_autoencoder_fve':1-float((reconstructed-z).square().sum()/(z-mean).square().sum()),
        'distinct_concept_graphs':len({tuple(sorted(values)) for values in selected.cpu().tolist()})}
    result['overall'].update({f'{name}_graph_fve':1-float((value-z).square().sum()/(z-mean).square().sum())
        for name,value in controls.items()})
    return result


def run(settings: dict) -> dict:
    if settings['automatic_scaling']:
        raise ValueError('Full-corpus scaling is disabled')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed']);random.seed(settings['seed'])
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    output = Path(settings['output_dir']);output.mkdir(parents=True, exist_ok=True)
    data = source_rows(settings)
    train_z = torch.stack([r['target'] for r in data['train']]).cuda()
    val_z = torch.stack([r['target'] for r in data['val']]).cuda()
    concepts, prototypes = catalogue(settings, data['train'])
    model = DiscreteConceptAutoencoder(concepts, prototypes, settings['semantic_budget'], settings['rank'], settings['logit_scale']).cuda()
    mean, variance = train_z.mean(0), train_z.var(0, unbiased=False).mean()
    notifier = PilotNotifications(output, settings['telegram'])
    fold = torch.tensor([int(hashlib.sha256(r['family'].encode()).hexdigest()[:8],16)%5 for r in data['train']],device='cuda')
    calibration, fit = fold == 0, fold != 0
    features = model.discrete_features(model.choose(model.scores(train_z),sample=False)).detach()
    ridge_scores=[]
    for ridge in settings['ridge_candidates']:
        model.fit_decoder(features[fit],train_z[fit],ridge)
        error=float((model.decode_symbols(model.choose(model.scores(train_z[calibration]),False))-train_z[calibration]).square().mean())
        ridge_scores.append({'ridge':ridge,'train_family_calibration_mse':error})
    ridge=min(ridge_scores,key=lambda r:r['train_family_calibration_mse'])['ridge']
    model.fit_decoder(features[fit],train_z[fit],ridge)
    initial=metrics(model,val_z,mean,data['val'])
    best_error=float((model.decode_symbols(model.choose(model.scores(train_z[calibration]),False))-train_z[calibration]).square().mean())
    identity={'format':'discrete_semantic_concept_autoencoder_v1','concepts':[{'label':c.label,'attributes':list(c.attributes)} for c in concepts],
        'vocabulary_checksum':model.vocabulary_checksum(),'settings':settings,'target_contract':{'kind':'pooled','normalization':'l2','channels':1152,
        'revision':'dd658faac399427308559e2c3ac1e99cbe43845d'},'training_mean':mean.cpu(),
        'scope':'Exact same frozen image vector is encoder input and MSE target. Hard graph of semantic presence concepts, no physical-instance counts or relational binding. Not a full scene graph.'}
    def save(path: Path, epoch: int, optimizer=None):
        torch.save({**identity,'model':model.state_dict(),'epoch':epoch,
            'optimizer':optimizer.state_dict() if optimizer else None,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},path)
    resuming = (output/'last.pt').exists()
    if not resuming:
        save(output/'initial.pt',0);save(output/'best.pt',0)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=0.)
    history=[];started=time.monotonic();start_epoch=0
    if resuming and (output/'audit.json').exists():
        history=json.loads((output/'audit.json').read_text()).get('retained_epoch_metrics',[])
    if resuming and (output/'epoch_metrics.jsonl').exists():
        history=[json.loads(line) for line in (output/'epoch_metrics.jsonl').read_text().splitlines() if line]
    if resuming:
        previous=torch.load(output/'last.pt',weights_only=True,map_location='cpu')
        if previous['format']!=identity['format'] or previous['vocabulary_checksum']!=model.vocabulary_checksum():
            raise ValueError('Concept autoencoder checkpoint architecture/ontology differs')
        for key in ['semantic_budget','rank','logit_scale','learning_rate','reference_kl_weight','seed',
                    'batch_size','independent_samples','minimum_attribute_support','source_run','source_vocabulary']:
            if previous['settings'][key]!=settings[key]:raise ValueError(f'Resume changes incompatible setting {key}')
        model.load_state_dict(previous['model']);optimizer.load_state_dict(previous['optimizer'])
        torch.set_rng_state(previous['torch_rng']);torch.cuda.set_rng_state_all(previous['cuda_rng'])
        start_epoch=previous['epoch']
        saved_best=torch.load(output/'best.pt',weights_only=True,map_location='cpu')
        current={k:v.clone() for k,v in model.state_dict().items()}
        model.load_state_dict(saved_best['model'])
        best_error=float((model.decode_symbols(model.choose(model.scores(train_z[calibration]),False))-train_z[calibration]).square().mean())
        model.load_state_dict(current)
        if (output/'state.json').exists():
            previous_state=json.loads((output/'state.json').read_text())
            if 'metrics' in previous_state and previous_state['metrics'] not in history:history.append(previous_state['metrics'])
    notifier.send(f'GraphBind SAME-VECTOR concept autoencoder: {len(concepts)} TRAIN-only semantic concepts, budget {settings["semantic_budget"]}; input and target are the SAME frozen1152-D SigLIP2 vector. Initial actual held-out FVE {json.dumps(initial)}. Named coarse presence-concept ablation, not full relational fidelity. Joint MSE+reference PL-policy KL follows; no annotation negatives.')
    try:
        for epoch in range(start_epoch,settings['joint_epochs']):
            order=torch.nonzero(fit).flatten();order=order[torch.randperm(len(order),device=order.device)]
            values=[]
            for start in range(0,len(order),settings['batch_size']):
                batch=train_z[order[start:start+settings['batch_size']]]
                optimizer.zero_grad(set_to_none=True)
                loss,state=model.joint_loss(batch,variance,settings['independent_samples'],settings['reference_kl_weight'])
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite concept autoencoder objective')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();values.append(state)
            with torch.no_grad():
                error=float((model.decode_symbols(model.choose(model.scores(train_z[calibration]),False))-train_z[calibration]).square().mean())
            if error<best_error:best_error=error;save(output/'best.pt',epoch+1,optimizer)
            save(output/'last.pt',epoch+1,optimizer)
            record={'epoch':epoch+1,'calibration_mse':error,'normalized_sample_mse':sum(s['normalized_mse'] for s in values)/len(values),
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,**ram_snapshot()};history.append(record)
            with (output/'epoch_metrics.jsonl').open('a') as handle:handle.write(json.dumps(record)+'\n')
            atomic_json(output/'state.json',{'stage':'joint','epoch':epoch+1,'epochs':settings['joint_epochs'],'metrics':record})
            notifier.send(f'GraphBind same-vector concept AE joint epoch{epoch+1}/{settings["joint_epochs"]}: {json.dumps(record)}')
        best=torch.load(output/'best.pt',weights_only=True,map_location='cpu');model.load_state_dict(best['model'])
        final=metrics(model,val_z,mean,data['val'])
        examples=[];invariants=[]
        with torch.no_grad():
            selected=model.choose(model.scores(val_z),False)
            for index,row in enumerate(data['val']):
                graph=model.graph(selected[index].cpu());vector=model.reconstruct_graph(graph)
                if index<6:
                    restored=model.reconstruct_graph(SceneGraph.model_validate_json(graph.model_dump_json()))
                    shuffled=graph.model_copy(update={'nodes':[n.model_copy(update={'id':f'x{i}'}) for i,n in enumerate(reversed(graph.nodes))]})
                    invariants.append({'json_max_abs':float((vector-restored).abs().max()),'permutation_max_abs':float((vector-model.reconstruct_graph(shuffled)).abs().max())})
                examples.append({'id':row['id'],'source':row['source'],'prediction':graph.model_dump(),'mse':float((vector-val_z[index]).square().mean())})
        report={'initial_actual_autoencoder':initial,'selected_actual_autoencoder':final,'selected_epoch':best['epoch'],
            'completed_joint_epochs':settings['joint_epochs'],'retained_epoch_metrics':history,
            'history_scope':'Early driver retained only its last epoch statistic; completed epoch counter and immutable checkpoints preserve completed work. Subsequent resumes append epoch_metrics.jsonl.',
            'ridge_calibration':ridge_scores,'concepts':len(concepts),
            'semantic_budget':model.budget,'unordered_code_bits':(math.lgamma(len(concepts)+1)-math.lgamma(model.budget+1)-math.lgamma(len(concepts)-model.budget+1))/math.log(2),
            'train_images':len(train_z),'validation_images':len(val_z),'invariants':invariants,'seconds':time.monotonic()-started,
            'scope':identity['scope'],'automatic_scaling':False}
        report.update(parameter_fit_images=int(fit.sum()),internal_train_calibration_images=int(calibration.sum()),
            resumed_from_epoch=start_epoch,elapsed_seconds_this_invocation=report.pop('seconds'),
            checkpoint_span_seconds=(output/'last.pt').stat().st_mtime-(output/'initial.pt').stat().st_mtime,
            timing_scope='Checkpoint span includes optimizer setup and writes. A report-only resume does not measure original optimizer-loop duration.')
        atomic_json(output/'audit.json',report);atomic_json(output/'actual_predictions.json',{'records':examples})
        atomic_json(output/'state.json',{'stage':'completed','automatic_scaling':False})
        notifier.send('GraphBind SAME-vector concept AE complete: '+json.dumps(final)+'. Graphs contain coarse category/attribute presence concepts, not full relational graphs. JSON/permutation checks recorded; no scaling.')
        print(json.dumps(report,indent=2),flush=True)
        return report
    finally:notifier.close()


if __name__=='__main__':run(json.loads(CONFIG.read_text()))

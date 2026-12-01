from collections import defaultdict
from pathlib import Path
import hashlib
import json
import random
import torch
from torch import Tensor
from .graph_canonical import canonical_graph_json
from .image_data import atomic_json
from .latent_graph_lm import GraphSampleError
from .relational_autoencoder import RelationalFeatureAutoencoder
from .relational_features import NativeFeatureContract, NativeFeatureRecord
from .schema import SceneGraph
from .symbolic_audit import symbolic_alignment


SPATIAL_ALIASES={'to the left of':'left of','to left of':'left of',
                 'to the right of':'right of','to right of':'right of'}


def normalize_spatial_spelling(graph: SceneGraph) -> SceneGraph:
    edges=[];seen=set()
    for edge in graph.edges:
        if edge.status!='present':continue
        value=edge.model_copy(update={'predicate':SPATIAL_ALIASES.get(edge.predicate,edge.predicate)})
        key=(value.source,value.target,value.predicate)
        if key not in seen:edges.append(value);seen.add(key)
    return graph.model_copy(update={'edges':edges})


def feature_for(row: dict, output: Path, contract: NativeFeatureContract) -> NativeFeatureRecord:
    path=output/'native_features'/f'{row["provenance"]["image_sha256"]}.pt'
    record=NativeFeatureRecord.load(path,contract)
    if record.image_sha256!=row['provenance']['image_sha256']:
        raise ValueError('Native image features differ from the registered source image bytes')
    return record


def family_interval(records: list[dict], numerator: str, denominator: str, seed: int,
                    repetitions: int = 1000) -> dict:
    groups=defaultdict(lambda:[0.,0.])
    for row in records:
        groups[row['family']][0]+=row[numerator];groups[row['family']][1]+=row[denominator]
    values=list(groups.values())
    if not values or sum(x[1] for x in values)<=0:return {'families':len(values),'estimate':None,'ci95':None}
    randomizer=random.Random(seed);samples=[]
    for _ in range(repetitions):
        draw=[values[randomizer.randrange(len(values))] for _ in values]
        samples.append(sum(x[0] for x in draw)/max(sum(x[1] for x in draw),1e-12))
    samples.sort()
    return {'families':len(values),'estimate':sum(x[0] for x in values)/max(sum(x[1] for x in values),1e-12),
            'ci95':[samples[int(.025*repetitions)],samples[min(repetitions-1,int(.975*repetitions))]],
            'bootstrap_unit':'complete image/edit family'}


def controlled_precision(prediction: SceneGraph, target: SceneGraph, row: dict, alignment: dict) -> dict:
    if row['provenance'].get('dataset')!='procedural_controlled_only' or 'complete_relation_scope' not in row['provenance']:
        raise ValueError('Precision requires an explicitly complete controlled scope; natural annotations are partial')
    mapping=alignment['target_to_prediction'];reverse={v:k for k,v in mapping.items()}
    true={(e.source,e.target,e.predicate) for e in target.edges if e.status=='present'}
    queries=row['provenance'].get('complete_edge_queries')
    query_set={(e['source'],e['target'],e['predicate']) for e in queries} if queries else None
    predicates=set(row['provenance']['complete_relation_scope'])
    evaluated=set()
    for edge in prediction.edges:
        if edge.predicate not in predicates:continue
        if edge.source not in reverse or edge.target not in reverse:
            if query_set is None:evaluated.add((f'unmatched:{edge.source}',f'unmatched:{edge.target}',edge.predicate))
            continue
        fact=(reverse[edge.source],reverse[edge.target],edge.predicate)
        if query_set is None or fact in query_set:evaluated.add(fact)
    truth=true if query_set is None else true&query_set
    correct=len(truth&evaluated)
    return {'correct_scoped_edges':correct,'predicted_scoped_edges':len(evaluated),'true_scoped_edges':len(truth),
        'precision':correct/len(evaluated) if evaluated else None,'recall':correct/len(truth) if truth else None,
        'scope':'Only declared fully specified controlled predicates/queries. Unspecified natural-image facts are never negatives.'}


@torch.no_grad()
def supplied_reconstruction(model: RelationalFeatureAutoencoder, rows: list[dict], output: Path,
                            arm: str, scope: str = 'graph') -> dict:
    errors=[];mean=getattr(model,f'{arm}_mean');variance=getattr(model,f'{arm}_variance')
    for index,row in enumerate(rows):
        target=feature_for(row,output,model.contract).values(arm).to(model.controller.device).clone()
        graph=SceneGraph.model_validate(row['graph'])
        wrong=SceneGraph.model_validate(rows[(index+7)%len(rows)]['graph'])
        prediction=model.reconstruct(graph,arm,scope)
        errors.append({'family':row['source_group'],'id':row['id'],
            'error':float(((prediction-target).square()/variance).mean()),
            'baseline':float(((mean-target).square()/variance).mean()),
            'wrong_error':float(((model.reconstruct(wrong,arm,scope)-target).square()/variance).mean())})
    denominator=sum(r['baseline'] for r in errors)
    return {'images_or_source_records':len(rows),'normalized_mse':sum(r['error'] for r in errors)/max(1,len(errors)),
        'fve':1-sum(r['error'] for r in errors)/max(denominator,1e-12),
        'wrong_graph_fve':1-sum(r['wrong_error'] for r in errors)/max(denominator,1e-12),
        'error_ratio_interval':family_interval(errors,'error','baseline',20261104),
        'records':errors,'scope':'Supplied partial source graphs: reconstructor diagnostic, not image-to-graph predictions.'}


@torch.no_grad()
def decoder_interventions(model: RelationalFeatureAutoencoder, rows: list[dict], output: Path,
                          arm: str) -> dict:
    records=[]
    for row in rows:
        graph=SceneGraph.model_validate(row['graph']).symbols_only()
        target=feature_for(row,output,model.contract).values(arm).to(model.controller.device).clone()
        reversed_graph=graph.model_copy(update={'edges':[e.model_copy(update={'source':e.target,'target':e.source}) for e in graph.edges]})
        ids=[n.id for n in graph.nodes];shift={value:ids[(i+1)%len(ids)] for i,value in enumerate(ids)}
        rebound=graph.model_copy(update={'edges':[e.model_copy(update={'source':shift[e.source],'target':shift[e.target]}) for e in graph.edges]})
        variants={'correct':graph,'reversed':reversed_graph,'binding_reassigned':rebound,
                  'edges_removed':graph.model_copy(update={'edges':[]})}
        scores={name:float(model.normalized_mse(model.reconstruct(value,arm),target,arm)) for name,value in variants.items()}
        changed={name:canonical_graph_json(value)!=canonical_graph_json(graph) for name,value in variants.items()}
        records.append({'id':row['id'],'family':row['source_group'],'kind':row.get('kind','natural_partial'),'mse':scores,
                        'canonical_graph_changed':changed})
    return {'records':records,'scope':'Graph edits are counterfactual analysis inputs, not newly asserted annotation negatives. Controlled and natural results are separate.'}


@torch.no_grad()
def actual_predictions(model: RelationalFeatureAutoencoder, rows: list[dict], output: Path, arm: str,
                        destination: Path, token_budget: int, progress=None) -> dict:
    destination.mkdir(parents=True,exist_ok=True);records=[];image_cache={}
    digest=hashlib.sha256()
    for name,value in model.learned_state().items():
        if name.endswith(f'.a.{arm}_parser') or name.endswith(f'.b.{arm}_parser') or name.startswith(f'readouts.{arm}_graph.') or name.endswith(f'.a.{arm}_graph') or name.endswith(f'.b.{arm}_graph') or name in {f'{arm}_mean',f'{arm}_variance'}:
            digest.update(name.encode());digest.update(value.float().numpy().tobytes())
    manifest_digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    identity={'format':'actual_graph_prediction_cache_v3','model_checksum':digest.hexdigest(),
              'contract_checksum':model.contract.fingerprint(),'vocabulary_checksum':model.vocabulary_checksum,
              'arm':arm,'generation_token_budget':token_budget,'sampling':'greedy',
              'evaluation_manifest_checksum':manifest_digest}
    if getattr(model, 'indexed_format', None) is not None:
        parser_contract = model.checkpoint_identity()
        identity.update({key: parser_contract[key] for key in
                         ('parser_format', 'parser_prompt_checksum', 'symbol_schema_checksum')})
    identity_path=destination/'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:
        raise ValueError('Prediction cache belongs to a different model/feature/ontology/generation contract or evaluation manifest; retain it and use a new evaluation directory')
    atomic_json(identity_path,identity)
    for index,row in enumerate(rows):
        artifact=destination/(row['id'].replace(':','_')+'.json')
        if artifact.exists():
            record=json.loads(artifact.read_text())
        else:
            features=feature_for(row,output,model.contract)
            try:
                cached=image_cache.get(features.image_sha256)
                if cached is not None and cached['status']=='failed_graph':
                    raise GraphSampleError(cached['error'])
                if cached is not None and cached['status']=='valid_complete_graph':
                    graph=SceneGraph.model_validate(cached['prediction']);generated_tokens=cached['generated_tokens'];raw_text=cached['raw_text']
                else:
                    graph,trace=model.generate_graph(features,arm,False,token_budget=token_budget)
                    generated_tokens=len(trace.tokens);raw_text=model.controller.last_generation.get('text')
            except (GraphSampleError,ValueError,TypeError) as error:
                record={'id':row['id'],'family':row['source_group'],'source':row['provenance']['dataset'],
                    'status':'failed_graph','error':str(error),'image_sha256':features.image_sha256,
                    'reused_same_image_graph':cached is not None,
                    'raw_text':cached.get('raw_text') if cached is not None and cached['status']=='failed_graph' else model.controller.last_generation.get('text'),
                    'generated_tokens':cached.get('generated_tokens') if cached is not None and cached['status']=='failed_graph' else len(model.controller.last_generation.get('tokens',[]))}
            else:
                supplied=SceneGraph.model_validate(row['graph'])
                audit=symbolic_alignment(graph,supplied)
                semantic=symbolic_alignment(normalize_spatial_spelling(graph),normalize_spatial_spelling(supplied))
                native=Path(row['image_path']);pixel=output/'pixels'/native.name
                record={'id':row['id'],'family':row['source_group'],'source':row['provenance']['dataset'],
                    'image_path':str(native if native.exists() else pixel),'prediction':graph.model_dump(),
                    'raw_text':raw_text,'generated_tokens':generated_tokens,'image_sha256':features.image_sha256,
                    'reused_same_image_graph':cached is not None,
                    'symbolic_audit':audit,'spatial_spelling_audit':semantic,
                    'status':'valid_complete_graph','canonical_graph':canonical_graph_json(graph)}
                target=features.values(arm).to(model.controller.device).clone()
                record['mean_baseline_mse']=float(model.normalized_mse(getattr(model,f'{arm}_mean'),target,arm))
                try:
                    reconstructed=model.reconstruct(graph,arm)
                except GraphSampleError as error:
                    record.update(normalized_mse=None,reconstruction_error=str(error))
                else:
                    record['normalized_mse']=float(model.normalized_mse(reconstructed,target,arm))
                if row['provenance']['dataset']=='procedural_controlled_only':
                    record['controlled_scope']=controlled_precision(normalize_spatial_spelling(graph),normalize_spatial_spelling(supplied),row,semantic)
            atomic_json(artifact,record)
        image_digest=record.get('image_sha256',row['provenance'].get('image_sha256'))
        if image_digest:image_cache[image_digest]=record
        records.append(record)
        if progress:progress(index+1,len(rows))
    valid=[r for r in records if r['status']=='valid_complete_graph']
    reconstructed=[r for r in valid if r['normalized_mse'] is not None]
    denominator=sum(r['mean_baseline_mse'] for r in reconstructed)
    fve=1-sum(r['normalized_mse'] for r in reconstructed)/denominator if denominator>0 else None
    supplied_all=sum(sum(edge.status=='present' for edge in SceneGraph.model_validate(row['graph']).edges) for row in rows)
    counts=defaultdict(int)
    for record in valid:
        for name,value in record['symbolic_audit']['counts'].items():counts[name]+=value
    result={'records':records,'total':len(rows),'valid':len(valid),'failed':len(rows)-len(valid),
        'reconstructed':len(reconstructed),'reconstruction_failed':len(valid)-len(reconstructed),
        'fve_valid_graphs_only':fve if len(reconstructed)==len(valid) else None,
        'fve_reconstructed_graphs_only':fve,
        'counts':dict(counts),'counts_scope':'Alignment counts on valid complete outputs only; failed attempts remain in the all-attempt coverage denominator.',
        'supplied_positive_edges_all_attempted':supplied_all,
        'positive_edge_coverage':counts['matched_edges']/max(1,supplied_all),
        'positive_edge_coverage_on_valid_graphs':counts['matched_edges']/max(1,counts['supplied_edges']),
        'mean_nodes':counts['predicted_nodes']/max(1,len(valid)),'mean_edges':counts['predicted_edges']/max(1,len(valid)),
        'distinct_canonical_graphs':len({r['canonical_graph'] for r in valid}),
        'scope':'Actual image features -> complete discrete relational graph -> identical native feature target. Natural source labels are partial: no natural precision claim. Failed generations are reported separately, never filled with tag sets.'}
    result['reconstruction_error_ratio_interval']=family_interval(reconstructed,'normalized_mse','mean_baseline_mse',20261104)
    result['unique_valid_image_bytes']=len({r['image_sha256'] for r in valid})
    semantic_counts=defaultdict(int)
    for record in valid:
        for name,value in record['spatial_spelling_audit']['counts'].items():semantic_counts[name]+=value
    result['semantic_positive_edge_coverage']=semantic_counts['matched_edges']/max(supplied_all,1)
    result['semantic_counts']=dict(semantic_counts)
    result['spatial_spelling_scope']='Predeclared left/right preposition aliases only. No on/above, ownership/action or category synonym merging; original graphs and exact audits remain retained.'
    scoped=[r['controlled_scope'] for r in valid if 'controlled_scope' in r]
    controlled_rows=[row for row in rows if row['provenance'].get('dataset')=='procedural_controlled_only' and 'complete_relation_scope' in row['provenance']]
    if controlled_rows:
        correct=sum(r['correct_scoped_edges'] for r in scoped);predicted=sum(r['predicted_scoped_edges'] for r in scoped)
        truth=sum(controlled_precision(SceneGraph(nodes=[]),normalize_spatial_spelling(SceneGraph.model_validate(row['graph'])),row,
            {'target_to_prediction':{}})['true_scoped_edges'] for row in controlled_rows)
        result['controlled_scoped_metrics']={'precision':correct/predicted if predicted else None,'recall':correct/truth if truth else None,
            'f1':2*correct/(predicted+truth) if predicted+truth else None,'correct_edges':correct,'predicted_edges':predicted,'true_edges':truth}
    source_summary={}
    for source in sorted({r['source'] for r in records}):
        selected=[r for r in valid if r['source']==source]
        scored=[r for r in reconstructed if r['source']==source]
        den=sum(r['mean_baseline_mse'] for r in scored)
        positive=sum(sum(edge.status=='present' for edge in SceneGraph.model_validate(row['graph']).edges) for row in rows if row['provenance']['dataset']==source)
        recovered=sum(r['symbolic_audit']['counts']['matched_edges'] for r in selected)
        source_summary[source]={'valid_records':len(selected),'total_records':sum(r['source']==source for r in records),
            'reconstructed_records':len(scored),
            'fve_valid_graphs_only':1-sum(r['normalized_mse'] for r in scored)/den if den>0 and len(scored)==len(selected) else None,
            'supplied_positive_edges':positive,'recovered_positive_edges':recovered,'positive_edge_coverage':recovered/max(positive,1)}
    result['by_source']=source_summary
    atomic_json(destination/'summary.json',result)
    return result


@torch.no_grad()
def actual_input_controls(model: RelationalFeatureAutoencoder, rows: list[dict], output: Path,
                           arm: str, destination: Path, token_budget: int) -> dict:
    destination.mkdir(parents=True,exist_ok=True);results=[]
    for index,row in enumerate(rows):
        original=feature_for(row,output,model.contract);target=original.values(arm).to(model.controller.device).clone()
        other=feature_for(rows[(index+1)%len(rows)],output,model.contract)
        mean=getattr(model,f'{arm}_mean').detach().cpu().to(original.levels.dtype)
        if arm=='pooled':mean=mean.expand(-1,model.contract.tokens,-1)
        mean_latents=type(original.latents)(original.latents.tensors,mean[0],list(mean[1:]),original.latents.revision,
            original.image_sha256,original.latents.prompt_hash,original.latents.spatial_merge_size)
        mean_record=NativeFeatureRecord(mean,mean_latents,original.image_sha256,original.contract_checksum)
        zero_latents=original.latents.controlled('zero')
        zero=NativeFeatureRecord(torch.zeros_like(original.levels),zero_latents,original.image_sha256,original.contract_checksum)
        for name,record in [('correct',original),('wrong_image',other),('mean_input',mean_record),('zero_input',zero)]:
            artifact=destination/f'{index}_{name}.json'
            if artifact.exists():results.append(json.loads(artifact.read_text()));continue
            try:
                graph,_=model.generate_graph(record,arm,False,token_budget=token_budget)
                value={'id':row['id'],'family':row['source_group'],'control':name,'prediction':graph.model_dump(),
                    'normalized_mse':float(model.normalized_mse(model.reconstruct(graph,arm),target,arm)),
                    'symbolic_audit':symbolic_alignment(graph,SceneGraph.model_validate(row['graph'])),'status':'valid_complete_graph'}
            except (GraphSampleError,ValueError,TypeError) as error:
                value={'id':row['id'],'family':row['source_group'],'control':name,'status':'failed_graph',
                    'error':str(error),'raw_text':model.controller.last_generation.get('text')}
            atomic_json(artifact,value);results.append(value)
    result={'records':results,'scope':'Paired input controls target the original correct image features. These deliberately corrupted inputs are controls, not same-input/target autoencoder samples or new annotation negatives.'}
    atomic_json(destination/'summary.json',result);return result

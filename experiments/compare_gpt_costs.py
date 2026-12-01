from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import time
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel, token_cost
from graphbind.graph_completion import CompletedGraph
from graphbind.image_data import atomic_json
from graphbind.region_completion import RegionCompletion,constrain_aliases,validate_region_batch
from graphbind.discovery import DiscoveredRegion
from graphbind.prompt_packing import compact_crop_prompt
from graphbind.vlm_comparison import VisualAnswers, scene_identity_checks, score_crop_labels, score_facts


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/gpt_cost_comparison.json'
SCHEMAS={'facts':VisualAnswers,'crops':RegionCompletion,'scene':CompletedGraph}


def run_comparison() -> dict:
    settings=json.loads(CONFIG.read_text());output=ROOT/settings['output_dir']
    ledger=RequestLedger(ROOT/settings['ledger_path'],settings['max_calls'],settings['max_usd'],settings['requests_per_minute'])
    tasks=[json.loads(p.read_text()) for p in sorted((ROOT/settings['tasks_dir']).glob('*.json'))]
    fact_gold=json.loads((ROOT/'configs/vlm_comparison_facts.json').read_text())['images']
    crop_gold=json.loads((ROOT/'configs/vlm_comparison_crop_gold.json').read_text())['images']
    jobs=[(name,TeacherModel(**model),task) for name,model in settings['variants'].items() for task in tasks]

    def process(job):
        name,model,task=job;started=time.perf_counter();destination=output/name/f"{task['id']}.json"
        if destination.exists():return json.loads(destination.read_text())
        task=dict(task)
        if name=='luna_none_compact':
            if task['kind']=='crops':task['prompt']=compact_crop_prompt(task['prompt'])
            else:
                source=output/'luna_none'/f"{task['id']}.json"
                if source.exists():
                    row=json.loads(source.read_text());row['variant']=name;row['reused_variant_task']=True
                    atomic_json(destination,row);return row
        schema=SCHEMAS[task['kind']];image_id=task['id'].split('_')[0]
        fingerprint=hashlib.sha256(json.dumps({'prompt':task['prompt'],'image':hashlib.sha256(Path(task['image_path']).read_bytes()).hexdigest(),
            'schema':task['schema'],'max_tokens':task['max_tokens']},sort_keys=True).encode()).hexdigest()
        archived=ROOT/settings['baseline_dir']/f"{task['id']}.json"
        row={'variant':name,'task_id':task['id'],'kind':task['kind'],'image_id':image_id,'fingerprint':fingerprint,'parsed':None,'error':None}
        teacher=None
        try:
            if name=='luna_low' and archived.exists() and fingerprint==task['fingerprint']:
                old=json.loads(archived.read_text())
                if old['task_fingerprint']!=fingerprint or old.get('error'):raise ValueError('Archived baseline does not match the current task')
                parsed=schema.model_validate(old['parsed']);metadata=old['metadata'];row['reused_baseline']=True
                cached=ROOT/settings['baseline_cache']/f"{metadata['cache_key']}.json"
                raw=json.loads(cached.read_text())['raw'] if cached.exists() else {}
                usage=raw.get('usage',{})
                metadata={**metadata,'usage':{**metadata['usage'],'cached_input_tokens':usage.get('input_tokens_details',{}).get('cached_tokens',0),
                    'reasoning_output_tokens':usage.get('output_tokens_details',{}).get('reasoning_tokens',old.get('reasoning_tokens',0))}}
            else:
                teacher=StructuredImageTeacher(model,ledger,ROOT/settings['cache_dir'],max_output_tokens=task['max_tokens'],
                    allow_paid_calls=settings['allow_paid_calls'],timeout=180,retries=0)
                parsed,metadata=teacher.generate(task['prompt'],schema,task['image_path'],json_schema=task['schema'])
                row['reused_baseline']=False
            row.update(parsed=parsed.model_dump(),metadata=metadata,
                standard_estimated_usd=(metadata['usage']['input_tokens']*model.input_usd_per_million+metadata['usage']['output_tokens']*model.output_usd_per_million)/1e6,
                cached_adjusted_estimated_usd=token_cost(model,metadata['usage']))
            if task['kind']=='facts':row['score']=score_facts(row['parsed'],fact_gold[image_id])
            elif task['kind']=='scene':row['score']=scene_identity_checks(row['parsed'],image_id)
            else:
                ids=[r['id'] for r in json.loads((ROOT/'runs/vlm_comparison_20261102/selection'/f'{image_id}.json').read_text())['selected_regions']]
                row['score']=score_crop_labels(row['parsed'],crop_gold[image_id],ids)
        except Exception as error:
            row['error']=f'{type(error).__name__}: {error}'
            if teacher is not None and teacher.last_cache_key:
                responses=list((ROOT/settings['cache_dir']).glob(f'{teacher.last_cache_key}.*.response.json'))
                if responses:
                    raw=json.loads(max(responses,key=lambda p:p.stat().st_mtime).read_text())
                    if raw.get('usage'):
                        usage=teacher.usage_from_response(raw)
                        row.update(metadata={'cache_key':teacher.last_cache_key,'usage':usage},
                            standard_estimated_usd=(usage['input_tokens']*model.input_usd_per_million+usage['output_tokens']*model.output_usd_per_million)/1e6,
                            cached_adjusted_estimated_usd=token_cost(model,usage))
        row['seconds']=time.perf_counter()-started;atomic_json(destination,row)
        print(json.dumps({'variant':name,'task':task['id'],'error':row['error'],'usd':row.get('standard_estimated_usd')}),flush=True)
        return row

    results=[]
    with ThreadPoolExecutor(max_workers=settings['workers']) as pool:
        for future in as_completed([pool.submit(process,job) for job in jobs]):results.append(future.result())
    for row in results:
        if row['kind']=='crops' and row['parsed']:
            try:
                selection=json.loads((ROOT/'runs/vlm_comparison_20261102/selection'/f"{row['image_id']}.json").read_text())['selected_regions']
                anchors=CompletedGraph.model_validate(json.loads((ROOT/'runs/vlm_comparison_20261102/anchors'/f"{row['image_id']}.json").read_text())['annotation'])
                regions=[DiscoveredRegion.model_validate(r) for r in selection]
                batch,_=constrain_aliases(RegionCompletion.model_validate(row['parsed']),regions,anchors)
                validate_region_batch(batch,regions,anchors);row['production_validation']=True
            except ValueError as error:row['production_validation']=False;row['validation_error']=str(error)
        if row['error'] and 'metadata' not in row:
            task=next(t for t in tasks if t['id']==row['task_id']);model=TeacherModel(**settings['variants'][row['variant']])
            teacher=StructuredImageTeacher(model,ledger,ROOT/settings['cache_dir'],max_output_tokens=task['max_tokens'])
            _,_,key=teacher.prepare_request(task['prompt'],SCHEMAS[task['kind']],task['image_path'],task['schema'])
            raw_paths=list((ROOT/settings['cache_dir']).glob(f'{key}.*.response.json'))
            if raw_paths:
                raw=json.loads(max(raw_paths,key=lambda p:p.stat().st_mtime).read_text());usage=teacher.usage_from_response(raw)
                row.update(metadata={'cache_key':key,'usage':usage},standard_estimated_usd=(usage['input_tokens']*model.input_usd_per_million+usage['output_tokens']*model.output_usd_per_million)/1e6,
                    cached_adjusted_estimated_usd=token_cost(model,usage))
                with ledger.connect() as connection:request_ids=[r[0] for r in connection.execute('SELECT id FROM requests WHERE cache_key=?',(key,))]
                for request_id in request_ids:ledger.settle(request_id,'invalid_output',usage,token_cost(model,usage))
        atomic_json(output/row['variant']/f"{row['task_id']}.json",row)
    summaries=[]
    for name in settings['variants']:
        rows=[r for r in results if r['variant']==name]
        summary={'variant':name,'tasks':len(rows),'errors':sum(bool(r['error']) for r in rows),
            'facts_correct':sum(r.get('score',{}).get('correct',0) for r in rows if r['kind']=='facts'),
            'facts_total':50,'crop_labels_correct':sum(r.get('score',{}).get('correct',0) for r in rows if r['kind']=='crops'),'crop_labels_total':40,
            'valid_scenes':sum(r['error'] is None for r in rows if r['kind']=='scene'),
            'usable_anchor_scenes':sum(r['error'] is None and r.get('score',{}).get('anchor_protocol',False) for r in rows if r['kind']=='scene'),
            'production_valid_crop_batches':sum(r.get('production_validation',False) for r in rows if r['kind']=='crops'),
            'standard_estimated_usd':sum(r.get('standard_estimated_usd',0) for r in rows),
            'cached_adjusted_estimated_usd':sum(r.get('cached_adjusted_estimated_usd',0) for r in rows),
            'reasoning_tokens':sum(r.get('metadata',{}).get('usage',{}).get('reasoning_output_tokens',0) for r in rows),
            'reused_baseline_tasks':sum(r.get('reused_baseline',False) for r in rows),
            'scene_checks':{r['image_id']:r.get('score',{}) for r in rows if r['kind']=='scene'}}
        summaries.append(summary)
    report={'scope':'Matched five-image development screening; 50 assistant-authored facts, 40 coarse labels, and scene/identity checks. Not held-out accuracy or a full 700-region/image annotation run.',
        'variants':summaries,'budget':ledger.summary(),'settings':settings}
    atomic_json(output/'report.json',report);print(json.dumps(report,indent=2));return report


if __name__=='__main__':
    run_comparison()

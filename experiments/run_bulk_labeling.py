from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import hashlib
import json
import shutil
import time
import traceback
import torch
from graphbind.annotation_client import AwaitingBatch, TeacherModel
from graphbind.batch_quality import audit_canonical_edges
from graphbind.batch_teacher import BatchStore, BatchTeacher
from graphbind.bulk_corpus import prepare_corpus
from graphbind.dataset_audit import audit_record
from graphbind.discovery import DiscoveredRegion, MergeConfig, RegionDiscovery
from graphbind.duplicate_audit import audit_duplicates
from graphbind.graph_completion import CompletedGraph
from graphbind.graph_review import review_animal_age_claims, review_graph
from graphbind.image_data import atomic_json, image_sha256
from graphbind.region_completion import complete_regions
from graphbind.relation_audit import audit_relations


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/bulk_labeling.json'


def saved_stage(path: Path, operation) -> dict:
    if path.exists():return json.loads(path.read_text())
    value=operation();atomic_json(path,value);return value


def advance_image(source: dict, settings: dict, output: Path, store: BatchStore) -> str:
    directory=output/'images'/source['id']
    if (directory/'final.json').exists():
        if not settings.get('audit_all_canonical_edges',False):return 'completed'
        final=json.loads((directory/'final.json').read_text())
        if 'canonical_edge_audit' in final:return 'completed'
        atomic_json(directory/'pre_canonical_quality.json',final)
        (directory/'final.json').unlink()
    if (directory/'quarantine.json').exists():return 'quarantined'
    discovery=json.loads((directory/'discovery.json').read_text())
    scene_teacher=BatchTeacher(store.model,store,8192)
    label_teacher=BatchTeacher(store.model,store,4096)
    review_teacher=BatchTeacher(store.model,store,12288)
    audit_teacher=BatchTeacher(store.model,store,4096)
    try:
        result=saved_stage(directory/'initial.json',lambda:complete_regions(discovery,scene_teacher,directory/'completion',
            settings['batch_size'],settings['crop_workers'],label_teacher,True))
        result=saved_stage(directory/'reviewed_base.json',lambda:review_graph(result,review_teacher))
        result=saved_stage(directory/'reviewed.json',lambda:review_animal_age_claims(result,review_teacher))
        result=saved_stage(directory/'localized.json',lambda:audit_relations(result,audit_teacher,directory/'relation_pairs.png'))
        result=saved_stage(directory/'deduplicated.json',lambda:audit_duplicates(result,audit_teacher,directory/'duplicate_pairs.png'))
        if (directory/'ownership.json').exists():result=json.loads((directory/'ownership.json').read_text())
        else:
            base=result;graph=CompletedGraph.model_validate(base['annotation'])
            mixed={n.id for n in graph.nodes if any(t in n.label.lower() for t in ['mixed','scene','region',' and '])}
            edges=[e for e in graph.edges if e.source in mixed and e.predicate in {'part of','in','contains','same instance as'}]
            chunks=[edges[i:i+16] for i in range(0,len(edges),16)]
            def check(index):
                path=directory/'ownership_batches'/f'{index:03d}.json'
                return saved_stage(path,lambda:audit_relations(base,audit_teacher,directory/'ownership_pairs'/f'{index:03d}.png',candidates=chunks[index])['localized_relation_audit'])
            audits=[];waiting=False
            with ThreadPoolExecutor(max_workers=settings['crop_workers']) as pool:
                futures=[pool.submit(check,i) for i in range(len(chunks))]
                for future in futures:
                    try:audits.append(future.result())
                    except AwaitingBatch:waiting=True
            if waiting:raise AwaitingBatch('Mixed-region ownership audits pending')
            remove=set()
            for audit in audits:
                candidates={c['index']:c for c in audit['candidates']}
                for judgment in audit['judgments']:
                    if not judgment['retain']:
                        edge=candidates[judgment['index']];remove.add((edge['source']['id'],edge['target']['id'],edge['predicate']))
            graph.edges=[e for e in graph.edges if (e.source,e.target,e.predicate) not in remove]
            result={**base,'annotation':graph.model_dump(),'graph':graph.symbols_only(),
                'mixed_region_ownership_audit':{'batches':audits,'removed_positive_assertions':len(remove)}}
            atomic_json(directory/'ownership.json',result)
        if (directory/'canonical.json').exists():result=json.loads((directory/'canonical.json').read_text())
        else:
            prior=result['duplicate_audit']
            result=audit_duplicates(result,audit_teacher,directory/'canonical_pairs.png',minimum_iou=.6,canonical_only=True)
            result['canonical_duplicate_audit']=result['duplicate_audit'];result['duplicate_audit']=prior
            atomic_json(directory/'canonical.json',result)
        if settings.get('audit_all_canonical_edges',False):
            result=saved_stage(directory/'canonical_quality.json',lambda:audit_canonical_edges(result,audit_teacher,directory/'canonical_quality_batches',saved_stage))
        audit=audit_record(result)
        if audit['conflicts']:
            atomic_json(directory/'quality_flags.json',audit)
            raise ValueError('Final graph has structural/ownership conflicts; retained for review')
        result['provenance'].update(source_group=source['source_group'],split=source['split'],review_status='unreviewed_by_human',
            annotation_transport='openai_batch',reasoning_effort='none')
        atomic_json(directory/'final.json',result)
        return 'completed'
    except AwaitingBatch:return 'awaiting_batch'
    except Exception as error:
        history=directory/'failures';history.mkdir(exist_ok=True)
        failure={'error':str(error),'type':type(error).__name__,'traceback':traceback.format_exc(),'time':time.time()}
        atomic_json(history/f'{time.time_ns()}.json',failure)
        if len(list(history.glob('*.json')))>=settings['max_image_failures']:
            atomic_json(directory/'quarantine.json',failure);return 'quarantined'
        return 'retry_required'


def write_dataset(output: Path, sources: list[dict]) -> dict:
    registry_path=ROOT/'data/pretraining/external_v1/families.json'
    registry=json.loads(registry_path.read_text()) if registry_path.exists() else {}
    manifest=[];paths={s:output/'dataset'/f'{s}.jsonl' for s in ['train','val','test']}
    (output/'dataset').mkdir(exist_ok=True)
    handles={s:p.with_suffix('.tmp').open('w') for s,p in paths.items()}
    try:
        for source in sources:
            family=registry.get('coco:'+str(int(source['id'])))
            if family and (family['quarantined'] or family['split']!=source['split']):
                atomic_json(output/'split_conflicts'/f"{source['id']}.json",{'source':source,'registry':family})
                continue
            path=output/'images'/source['id']/'final.json'
            if not path.exists():continue
            record=json.loads(path.read_text());audit=audit_record(record)
            source_group=family['source_group'] if family else source['source_group']
            row={'id':source['id'],'image_path':source['image_path'],'source_group':source_group,
                'split':source['split'],'review_status':'unreviewed_by_human','graph':record['graph'],'annotation_path':str(path)}
            handles[source['split']].write(json.dumps(row)+'\n')
            manifest.append({'id':source['id'],'split':source['split'],'image_sha256':source['image_sha256'],
                'source_group':source_group,'annotation_path':str(path),
                'annotation_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'regions':audit['regions'],'nodes':audit['nodes'],'edges':audit['edges']})
    finally:
        for handle in handles.values():handle.close()
    for path in paths.values():path.with_suffix('.tmp').replace(path)
    report={'images':manifest,'completed':len(manifest),'requested':len(sources),'human_approved':False,
        'training_started':False,'ontology_fitted':False,'splits':{s:sum(r['split']==s for r in manifest) for s in paths}}
    atomic_json(output/'dataset_manifest.json',report);return report


def run_worker(config_path: Path=CONFIG) -> None:
    settings=json.loads(config_path.read_text());output=ROOT/settings['output_dir'];output.mkdir(parents=True,exist_ok=True)
    lock=(output/'worker.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=prepare_corpus(settings,ROOT,output)
    if not settings.get('allow_corpus_expansion',False):
        sources=sources[:settings['first_cohort_size']]
    model=TeacherModel(**settings['teacher']);store=BatchStore(output/'batch',model,settings['max_usd'])
    policy={name:hashlib.sha256((ROOT/'graphbind'/name).read_bytes()).hexdigest() for name in [
        'region_completion.py','graph_review.py','relation_audit.py','duplicate_audit.py','prompt_packing.py','batch_teacher.py',
        'discovery.py','pfrpn_discovery.py','yoloe_discovery.py']}
    discovery_config=json.loads((ROOT/settings['discovery_config']).read_text())
    discovery_identity={k:discovery_config[k] for k in ['half','merge','yoloe','pfrpn']}
    discovery_identity['checkpoint_hashes']={}
    for name in ['yoloe','pfrpn']:
        with Path(discovery_config[name]['checkpoint']).open('rb') as handle:
            discovery_identity['checkpoint_hashes'][name]=hashlib.file_digest(handle,'sha256').hexdigest()
    identity={'policy':policy,'model':model.__dict__,'batch_size':settings['batch_size'],'discovery':discovery_identity}
    identity_path=output/'run_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:raise ValueError('Worker policy changed; preserve this run and create a new version')
    atomic_json(identity_path,identity)
    engine=None;cycle=0
    while True:
        settings=json.loads(config_path.read_text());store.max_usd=settings['max_usd']
        if shutil.disk_usage(output).free<settings['minimum_free_gib']*1024**3:raise RuntimeError('Storage reserve reached; no further work submitted')
        if settings['allow_paid_calls']:store.poll()
        missing=[r['image_path'] for r in sources if not Path(r['image_path']).is_file()]
        if missing:
            atomic_json(output/'missing_pixels_stop.json',{'missing':missing,
                'reason':'Restore registered source pixels before replay; missing storage is not an annotation failure',
                'budget':store.summary()})
            break
        completed=[r for r in sources if (output/'images'/r['id']/'final.json').exists()]
        quarantined=[r for r in sources if (output/'images'/r['id']/'quarantine.json').exists()]
        finished_ids={r['id'] for r in completed+quarantined}
        if len(finished_ids)>=settings['first_cohort_size'] and not settings.get('allow_corpus_expansion',False):
            atomic_json(output/'canary_review_pending.json',{'completed':len(completed),'quarantined':len(quarantined),
                'reason':'Full crop/relation canary requires inspection before corpus expansion','budget':store.summary()})
            break
        opened=[r for r in sources if (output/'images'/r['id']/'discovery.json').exists() and r['id'] not in finished_ids]
        limit=settings['first_cohort_size'] if len(completed)+len(quarantined)<settings['first_cohort_size'] else settings['max_open_images']
        if len(completed)+len(quarantined)>=settings['first_cohort_size'] and len(quarantined)/max(1,len(completed)+len(quarantined))>settings['max_failure_fraction']:
            raise RuntimeError('Canary failure threshold exceeded; next cohort was not admitted')
        candidates=[r for r in sources if r['id'] not in finished_ids and not (output/'images'/r['id']/'discovery.json').exists()][:max(0,limit-len(opened))]
        if candidates:
            if engine is None:
                from graphbind.pfrpn_discovery import PFRPNDiscovery
                from graphbind.yoloe_discovery import YOLOEDiscovery
                config=json.loads((ROOT/settings['discovery_config']).read_text())
                torch.set_num_threads(config['cpu_threads']);torch.set_float32_matmul_precision('high')
                engine=RegionDiscovery(YOLOEDiscovery(**config['yoloe'],device=config['device'],half=config['half']),
                    PFRPNDiscovery(**config['pfrpn'],device=config['device'],half=config['half']),MergeConfig(**config['merge']),parallel=False)
            prepared=[]
            for source in candidates:
                if image_sha256(source['image_path'])!=source['image_sha256']:raise ValueError('Corpus image bytes changed')
                try:
                    result=engine.discover(source['image_path']);atomic_json(output/'images'/source['id']/'discovery.json',result)
                    prepared.append(source)
                except Exception as error:
                    atomic_json(output/'images'/source['id']/'quarantine.json',{'stage':'discovery','error':str(error),'traceback':traceback.format_exc()})
            opened+=prepared
        states={}
        with ThreadPoolExecutor(max_workers=settings['image_workers']) as pool:
            for state in pool.map(lambda source:advance_image(source,settings,output,store),opened):states[state]=states.get(state,0)+1
        if settings['allow_paid_calls']:
            store.submit(settings['max_active_batches'],settings['max_rows_per_batch'],settings['max_batch_bytes'])
        completed=[r for r in sources if (output/'images'/r['id']/'final.json').exists()]
        quarantined=[r for r in sources if (output/'images'/r['id']/'quarantine.json').exists()]
        report={'requested':len(sources),'completed':len(completed),'quarantined':len(quarantined),'open_images':len(opened),
            'cycle_states':states,'budget':store.summary(),'updated_at':time.time(),'paid_submission_enabled':settings['allow_paid_calls']}
        atomic_json(output/'status.json',report);print(json.dumps(report),flush=True)
        if completed:write_dataset(output,sources)
        cycle+=1
        if len(completed)+len(quarantined)==len(sources):break
        if not settings['allow_paid_calls']:break
        if settings['max_cycles'] is not None and cycle>=settings['max_cycles']:break
        summary=store.summary()
        if not any(b['state'] in {'reserved','submitting','active'} for b in summary['batches']) and summary['requests'].get('queued',0) and settings['max_usd']-summary['charged_or_reserved_usd']<summary['minimum_queued_reservation']:
            atomic_json(output/'budget_stop.json',summary)
            break
        time.sleep(settings['poll_seconds'])
    if engine:engine.close()


if __name__=='__main__':
    try:run_worker()
    except Exception as error:
        settings=json.loads(CONFIG.read_text())
        atomic_json(ROOT/settings['output_dir']/'worker_error.json',{'error':str(error),'traceback':traceback.format_exc(),'time':time.time()})
        raise

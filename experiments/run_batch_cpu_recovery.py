from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import hashlib
import json
import shutil
import time
from graphbind.annotation_client import TeacherModel
from graphbind.batch_teacher import BatchStore
from graphbind.batch_recovery import RecoveryBatchTeacher
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import registered_coco_pixels
from graphbind.pretraining_pilot import PilotNotifications
from experiments import run_bulk_labeling as pipeline


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/batch_cpu_recovery.json'


def prepare(settings: dict) -> tuple[list[dict],list[dict]]:
    original=ROOT/settings['original_run'];output=ROOT/settings['output_dir']
    sources=json.loads((original/'corpus.json').read_text())['images']
    registry=json.loads((ROOT/'data/pretraining/external_v1/families.json').read_text())
    selected=[]
    for source in sources:
        family=registry.get('coco:'+str(int(source['id'])))
        if family and (family['quarantined'] or family['split']!=source['split']):continue
        selected.append(source)
        if len(selected)==settings['target_images']:break
    atomic_json(output/'dataset_queue.json',{'images':selected,'target':settings['target_images'],
        'gpu_discovery_enabled':settings.get('gpu_discovery_enabled',False),'original_selection':str(original/'corpus.json'),
        'status':'waiting_for_gpu_discovery_except_cached_canary'})
    ready=[]
    for source in sources[:25]:
        old=original/'images'/source['id'];dest=output/'images'/source['id']
        if not (old/'discovery.json').exists():continue
        pixels=registered_coco_pixels(source['image_path'],source['image_sha256'],ROOT/'.cache/batch_pixels')
        if not dest.exists():
            shutil.copytree(old,dest,ignore=shutil.ignore_patterns('failures','quarantine.json'))
            for path in dest.rglob('*.json'):
                value=json.loads(path.read_text())
                def relocate(item):
                    if isinstance(item,str):return str(pixels) if item==source['image_path'] else item
                    if isinstance(item,list):return [relocate(v) for v in item]
                    if isinstance(item,dict):return {k:relocate(v) for k,v in item.items()}
                    return item
                atomic_json(path,relocate(value))
            identity=dest/'completion/identity.json'
            if identity.exists():
                value=json.loads(identity.read_text());record=json.loads((dest/'discovery.json').read_text())
                value['discovery_sha256']=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
                atomic_json(identity,value)
            atomic_json(dest/'recovery_provenance.json',{'original':str(old),'pixels':str(pixels),
                'original_image_sha256':source['image_sha256'],'original_failures_retained':True})
        ready.append({**source,'image_path':str(pixels)})
    return selected,ready


def run() -> None:
    settings=json.loads(CONFIG.read_text());output=ROOT/settings['output_dir'];output.mkdir(parents=True,exist_ok=True)
    lock=(output/'worker.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    notifications=PilotNotifications(output,settings['telegram'])
    try:
        selected,ready=prepare(settings)
        original=ROOT/settings['original_run'];model=TeacherModel(**json.loads((original/'batch/model.json').read_text()))
        store=BatchStore(original/'batch',model,settings['max_usd'])
        pipeline.BatchTeacher=RecoveryBatchTeacher
        options=json.loads((ROOT/'configs/bulk_labeling.json').read_text())
        options['audit_all_canonical_edges']=settings.get('audit_all_canonical_edges',False)
        notifications.send(f'CPU Batch labeling started. Target {len(selected)} dataset images; {len(ready)} cached images available. GPU discovery runs separately when enabled. Shared TOTAL budget $50, including previous requests. Original failures retained; source hashes verified.')
        previous=None
        while True:
            if shutil.disk_usage(output).free<100*1024**3:raise RuntimeError('Internal storage reserve reached')
            store.poll()
            if settings.get('dataset_expansion',False):
                known={row['id'] for row in ready}
                for row in selected:
                    discovery=output/'images'/row['id']/'discovery.json'
                    if row['id'] not in known and discovery.exists():
                        value=json.loads(discovery.read_text())
                        ready.append({**row,'image_path':value['image_path']})
                opened=[row for row in ready if not (output/'images'/row['id']/'quarantine.json').exists() and
                    (not (output/'images'/row['id']/'final.json').exists() or
                     (settings.get('audit_all_canonical_edges',False) and 'canonical_edge_audit' not in json.loads((output/'images'/row['id']/'final.json').read_text())))][:settings.get('max_open_images',25)]
            else:opened=ready
            with ThreadPoolExecutor(max_workers=2) as pool:
                states=list(pool.map(lambda row:pipeline.advance_image(row,options,output,store),opened))
            shards=store.submit(max_active=2,max_rows=128,max_bytes=64_000_000)
            report={'time':time.time(),'target_images':len(selected),'gpu_discovery_enabled':False,
                'cached_canary':len(ready),'completed':sum((output/'images'/row['id']/'final.json').exists() for row in ready),'quarantined':sum((output/'images'/row['id']/'quarantine.json').exists() for row in ready),
                'awaiting_batch':states.count('awaiting_batch'),'budget':store.summary(),
                'new_shards':shards,'state':'dataset_batch_labeling' if settings.get('dataset_expansion',False) else 'cpu_batch_recovery','expansion':settings.get('dataset_expansion',False)}
            atomic_json(output/'status.json',report);print(json.dumps(report),flush=True)
            exportable=ready
            if settings.get('audit_all_canonical_edges',False):
                exportable=[row for row in ready if (output/'images'/row['id']/'final.json').exists() and
                    'canonical_edge_audit' in json.loads((output/'images'/row['id']/'final.json').read_text())]
            pipeline.write_dataset(output,exportable)
            signature=(report['completed'],report['quarantined'],report['budget']['requests'])
            if signature!=previous:
                notifications.send(f"Batch labeling: {report['completed']}/{len(ready)} ready images finalized, {report['quarantined']} quarantined; target {len(selected)}. Estimated charged/reserved ${report['budget']['charged_or_reserved_usd']:.4f}/$50. Discovery is a separate producer.")
                previous=signature
            producer_done=(output/'discovery_complete.json').exists()
            if report['completed']+report['quarantined']==len(ready) and (not settings.get('dataset_expansion',False) or producer_done):
                atomic_json(output/'canary_review_pending.json',report);break
            budget=store.summary()
            if not any(b['state'] in {'reserved','submitting','active'} for b in budget['batches']) and budget['minimum_queued_reservation'] is not None and settings['max_usd']-budget['charged_or_reserved_usd']<budget['minimum_queued_reservation']:
                atomic_json(output/'budget_stop.json',budget);break
            time.sleep(settings['poll_seconds'])
    except Exception as error:
        atomic_json(output/'worker_error.json',{'type':type(error).__name__,'error':str(error)})
        notifications.send(f'Batch CPU recovery stopped: {type(error).__name__}: {error}')
        raise
    finally:notifications.close()


if __name__=='__main__':run()

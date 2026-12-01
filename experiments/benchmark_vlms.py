from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import importlib.metadata
import json
import os
import threading
import time
import psutil
import torch
from graphbind.annotation_client import RequestLedger, TeacherModel
from graphbind.graph_completion import CompletedGraph
from graphbind.image_data import atomic_json
from graphbind.local_vlm import LocalVLM
from graphbind.timed_luna import TimedLunaTeacher
from graphbind.vlm_comparison import ComparisonTask, VisualAnswers, crop_task, facts_task, scene_task


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/"configs/vlm_comparison.json"
MODEL_KEY=os.environ.get("GRAPHBIND_VLM_MODEL_KEY","qwen3_vl_2b")


def settings():
    return json.loads(CONFIG.read_text())


def tasks_for(kind,config):
    directory=ROOT/config['output_dir']
    facts=json.loads((ROOT/config['facts_path']).read_text())['images']
    tasks=[]
    for image_id in config['image_ids']:
        record=json.loads((directory/'discovery'/f'{image_id}.json').read_text())
        if kind=='scene':
            task=scene_task(record,image_id)
        elif kind=='facts':
            task=facts_task(record,image_id,facts[image_id])
        else:
            anchors=CompletedGraph.model_validate(json.loads((directory/'anchors'/f'{image_id}.json').read_text())['annotation'])
            task=crop_task(record,image_id,anchors,directory)
        atomic_json(directory/'tasks'/f'{task.id}.json',{'id':task.id,'kind':kind,'image_path':task.image_path,
            'prompt':task.prompt,'schema':task.schema.model_json_schema(),'max_tokens':task.max_tokens,'fingerprint':task.fingerprint()})
        tasks.append(task)
    return tasks


def run_luna():
    config=settings();directory=ROOT/config['output_dir'];out=directory/'luna'
    ledger=RequestLedger(directory/'luna_budget.sqlite3',30,2.0,60)
    teacher=TimedLunaTeacher(TeacherModel(reasoning_effort='low'),ledger,directory/'luna_cache',
        max_output_tokens=4096,allow_paid_calls=True,timeout=300)
    all_rows=[]
    for kind in ['scene','facts','crops']:
        teacher.max_output_tokens=1024 if kind=='facts' else 4096
        tasks=tasks_for(kind,config)
        started=time.perf_counter()
        def process(task):
            begin=time.perf_counter()
            try:
                parsed,meta=teacher.generate(task.prompt,task.schema,task.image_path)
                timing={} if meta['cache_hit'] else teacher.local.last_timing
                row={'task_id':task.id,'kind':kind,'image_id':task.image_id,'task_fingerprint':task.fingerprint(),
                    'parsed':parsed.model_dump(),'error':None,'metadata':meta,'cache_hit':meta['cache_hit'],
                    'end_to_end_seconds':time.perf_counter()-begin,**timing}
                if kind=='scene':
                    atomic_json(directory/'luna_scenes'/f'{task.image_id}.json',{'annotation':parsed.model_dump(),'request':meta})
                    anchor_path=directory/'anchors'/f'{task.image_id}.json'
                    if not anchor_path.exists():
                        atomic_json(anchor_path,{'annotation':parsed.model_dump(),'source':'matched Luna scene probe','request':meta})
            except (ValueError,RuntimeError) as error:
                row={'task_id':task.id,'kind':kind,'image_id':task.image_id,'task_fingerprint':task.fingerprint(),
                    'parsed':None,'error':str(error),'end_to_end_seconds':time.perf_counter()-begin}
            atomic_json(out/f'{task.id}.json',row)
            print(json.dumps({'model':'luna','task':task.id,'seconds':row['end_to_end_seconds'],'error':row['error']}),flush=True)
            return row
        with ThreadPoolExecutor(max_workers=5) as pool:
            rows=list(pool.map(process,tasks))
        all_rows.extend(rows)
        atomic_json(out/f'{kind}_batch.json',{'seconds':time.perf_counter()-started,'rows':rows,'concurrency':5})
    atomic_json(out/'summary.json',{'rows':all_rows,'budget':ledger.summary(),'settings':config})


class MemoryMonitor:
    def __init__(self):
        self.samples=[];self.stop=threading.Event();self.thread=threading.Thread(target=self.sample,daemon=True)

    def sample(self):
        while not self.stop.is_set():
            memory=psutil.virtual_memory();swap=psutil.swap_memory()
            self.samples.append({'time':time.time(),'used':memory.used,'available':memory.available,'swap_used':swap.used,'swap_in':swap.sin,'swap_out':swap.sout})
            self.stop.wait(.5)


def run_local(model_key=MODEL_KEY):
    config=settings();model=config['models'][model_key];directory=ROOT/config['output_dir'];out=directory/model_key
    if (out/'summary.json').exists():
        raise FileExistsError('Completed benchmark exists; choose a fresh output directory to retain evidence')
    torch.set_num_threads(config['cpu_threads']);torch.set_float32_matmul_precision('high')
    monitor=MemoryMonitor();monitor.thread.start()
    started=time.perf_counter()
    local=LocalVLM(model,config)
    loading=time.perf_counter()-started
    groups=[]
    try:
        for kind in ['facts','scene','crops']:
            tasks=tasks_for(kind,config)
            warm=ComparisonTask('warmup_'+kind,kind,tasks[0].image_id,tasks[0].image_path,
                'Return a minimal JSON object with every list empty and any string empty. Do not describe the image.\n'+json.dumps(tasks[0].schema.model_json_schema()),tasks[0].schema,256)
            warm_rows,warm_seconds=local.generate([warm],warmup=True)
            atomic_json(out/f'{kind}_warmup.json',{'rows':warm_rows,'seconds':warm_seconds})
            rows,seconds=local.generate(tasks)
            for row in rows:
                atomic_json(out/f"{row['task_id']}.json",row)
                print(json.dumps({'model':model_key,'task':row['task_id'],'ttft':row['ttft_seconds'],'tokens':row['output_tokens'],'error':row['error']}),flush=True)
            groups.append({'kind':kind,'seconds':seconds,'batch_size':len(tasks),'requests_per_second':len(tasks)/seconds,'rows':rows})
            atomic_json(out/'progress.json',{'groups':groups,'loading_seconds':loading})
    finally:
        monitor.stop.set();monitor.thread.join()
        atomic_json(out/'memory.json',monitor.samples)
    summary={'model':model_key,'model_settings':model,'settings':config,'loading_seconds':loading,'groups':groups,
        'versions':{k:importlib.metadata.version(k) for k in ['torch','vllm','transformers']},'gpu':torch.cuda.get_device_name(0),
        'memory':{'peak_host_used_bytes':max(s['used'] for s in monitor.samples),'minimum_host_available_bytes':min(s['available'] for s in monitor.samples),
            'peak_swap_used_bytes':max(s['swap_used'] for s in monitor.samples),'swap_in_delta':monitor.samples[-1]['swap_in']-monitor.samples[0]['swap_in'],
            'swap_out_delta':monitor.samples[-1]['swap_out']-monitor.samples[0]['swap_out']}}
    atomic_json(out/'summary.json',summary)
    local.llm.llm_engine.engine_core.shutdown()


if __name__=='__main__':
    run_local()

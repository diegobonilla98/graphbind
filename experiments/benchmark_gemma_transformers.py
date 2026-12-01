from pathlib import Path
import json
import threading
import time
import torch
from experiments.benchmark_vlms import MemoryMonitor, settings, tasks_for
from graphbind.image_data import atomic_json
from graphbind.transformers_vlm import TransformersVLM
from graphbind.vlm_comparison import ComparisonTask


ROOT=Path(__file__).resolve().parents[1]


if __name__=='__main__':
    config=settings();model=config['models']['gemma4_12b'];out=ROOT/config['output_dir']/'gemma4_transformers'
    if (out/'summary.json').exists():raise FileExistsError('Native Transformers benchmark already completed')
    torch.set_num_threads(config['cpu_threads']);torch.set_float32_matmul_precision('high');torch.manual_seed(config['seed'])
    monitor=MemoryMonitor();monitor.thread.start();start=time.perf_counter()
    groups=[]
    try:
        local=TransformersVLM(model,config);loading=time.perf_counter()-start
        for kind in ['facts','scene','crops']:
            tasks=tasks_for(kind,config)
            warm=ComparisonTask('warmup_'+kind,kind,tasks[0].image_id,tasks[0].image_path,
                'Return a minimal JSON object with every list empty and any string empty.\n'+json.dumps(tasks[0].schema.model_json_schema()),tasks[0].schema,256)
            rows,seconds=local.generate([warm],True);atomic_json(out/f'{kind}_warmup.json',{'rows':rows,'seconds':seconds})
            rows,seconds=local.generate(tasks)
            for row in rows:
                atomic_json(out/f"{row['task_id']}.json",row)
                print(json.dumps({'model':'gemma4_transformers','task':row['task_id'],'error':row['error'],'ttft':row['ttft_seconds'],'tokens':row['output_tokens']}),flush=True)
            groups.append({'kind':kind,'seconds':seconds,'batch_size':len(tasks),'rows':rows})
            atomic_json(out/'progress.json',{'groups':groups,'loading_seconds':loading})
    finally:
        monitor.stop.set();monitor.thread.join();atomic_json(out/'memory.json',monitor.samples)
    atomic_json(out/'summary.json',{'model':'gemma4_transformers','backend':'native transformers BF16 SDPA, no grammar constraint',
        'loading_seconds':loading,'groups':groups,'settings':config,'memory':{
            'peak_host_used_bytes':max(s['used'] for s in monitor.samples),'minimum_host_available_bytes':min(s['available'] for s in monitor.samples),
            'peak_swap_used_bytes':max(s['swap_used'] for s in monitor.samples),'swap_in_delta':monitor.samples[-1]['swap_in']-monitor.samples[0]['swap_in'],
            'swap_out_delta':monitor.samples[-1]['swap_out']-monitor.samples[0]['swap_out']}})

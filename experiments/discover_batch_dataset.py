from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import json
import shutil
import subprocess
import time
import torch
from graphbind.discovery import MergeConfig,RegionDiscovery
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import registered_coco_pixels
from graphbind.pfrpn_discovery import PFRPNDiscovery
from graphbind.pretraining_pilot import PilotNotifications
from graphbind.yoloe_discovery import YOLOEDiscovery


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/batch_cpu_recovery.json'


def gpu_busy() -> bool:
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
    return bool(result.stdout.strip())


def run() -> None:
    settings=json.loads(CONFIG.read_text());output=ROOT/settings['output_dir']
    lock=(output/'discovery.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not settings.get('gpu_discovery_enabled',False):raise RuntimeError('GPU discovery is disabled')
    if gpu_busy():raise RuntimeError('GPU has an active compute process; discovery was not started')
    sources=json.loads((output/'dataset_queue.json').read_text())['images']
    pending=[row for row in sources if not (output/'images'/row['id']/'discovery.json').exists()]
    config=json.loads((ROOT/'configs/discovery.json').read_text())
    notifications=PilotNotifications(output,settings['telegram']);engine=None
    started=time.monotonic();failed=[]
    try:
        torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
        engine=RegionDiscovery(YOLOEDiscovery(**config['yoloe'],device=config['device'],half=config['half']),
            PFRPNDiscovery(**config['pfrpn'],device=config['device'],half=config['half']),MergeConfig(**config['merge']),parallel=False)
        def pixels(row):return registered_coco_pixels(row['image_path'],row['image_sha256'],ROOT/'.cache/batch_pixels')
        notifications.send(f'Dataset discovery started on idle GPU: {len(pending)} missing of {len(sources)} selected images. YOLOE + PF-RPN; all regions retained. Batch ledger remains capped at $50 total.')
        with ThreadPoolExecutor(max_workers=2) as pool:
            for index,(row,path) in enumerate(zip(pending,pool.map(pixels,pending))):
                if shutil.disk_usage(output).free<100*1024**3:raise RuntimeError('Internal storage reserve reached')
                try:
                    record=engine.discover(str(path))
                    if record['image_sha256']!=row['image_sha256']:raise ValueError('Discovery source hash changed')
                    atomic_json(output/'images'/row['id']/'discovery.json',record)
                except Exception as error:
                    failed.append(row['id']);atomic_json(output/'discovery_failures'/f"{row['id']}.json",{'source':row,'error':str(error)})
                report={'processed':index+1,'requested':len(pending),'failures':failed,'elapsed_seconds':time.monotonic()-started}
                atomic_json(output/'discovery_status.json',report)
                if (index+1)%50==0:notifications.send(f'Dataset discovery {index+1}/{len(pending)}, {len(failed)} failures; elapsed {report["elapsed_seconds"]/60:.1f} min.')
        atomic_json(output/'discovery_complete.json',report if pending else {'processed':0,'requested':0,'failures':[]})
        notifications.send(f'Dataset discovery completed: {len(pending)} processed, {len(failed)} failures retained. CPU Batch labeling continues separately.')
    except Exception as error:
        atomic_json(output/'discovery_error.json',{'type':type(error).__name__,'error':str(error)})
        notifications.send(f'Dataset discovery stopped: {type(error).__name__}: {error}');raise
    finally:
        if engine:engine.close()
        notifications.close()


if __name__=='__main__':run()

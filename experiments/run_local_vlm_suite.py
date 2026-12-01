from pathlib import Path
import json
import os
import subprocess
import sys
import time
from graphbind.image_data import atomic_json


ROOT=Path(__file__).resolve().parents[1]
MODELS=["qwen3_vl_2b","gemma4_12b","qwen36_35b_a3b"]
OUTPUT=ROOT/"runs/vlm_comparison_20261102"


if __name__=='__main__':
    rows=[]
    for model in MODELS:
        start=time.perf_counter()
        environment={**os.environ,"GRAPHBIND_VLM_MODEL_KEY":model,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
        with (OUTPUT/f'{model}_stdout.txt').open('w') as log:
            process=subprocess.run([sys.executable,'-m','experiments.benchmark_vlms'],cwd=ROOT,env=environment,
                stdout=log,stderr=subprocess.STDOUT,timeout=1200,check=False)
        row={'model':model,'exit_code':process.returncode,'elapsed_seconds':time.perf_counter()-start}
        rows.append(row);atomic_json(OUTPUT/'suite_status.json',rows);print(json.dumps(row),flush=True)

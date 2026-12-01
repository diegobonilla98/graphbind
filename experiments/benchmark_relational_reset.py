from pathlib import Path
import json
import time
import torch
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder
from graphbind.relational_data import prepare_reset_selection,controlled_reset_suite,reset_vocabulary
from graphbind.relational_diagnostics import feature_information_diagnostic,workload_benchmark
from graphbind.relational_features import NativeFeatureContract

CONFIG=Path(__file__).resolve().parents[1]/'configs/relational_reset.json'


def benchmark(settings: dict) -> dict:
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed']);torch.set_float32_matmul_precision('high')
    output=Path(settings['output_dir']);started=time.monotonic()
    selection=prepare_reset_selection(settings);controlled=controlled_reset_suite(settings);contract=NativeFeatureContract()
    information=feature_information_diagnostic(controlled,output,contract,settings['seed'])
    print(json.dumps({'feature_information':{arm:value['accuracy'] for arm,value in information['arms'].items()}}),flush=True)
    controller=LatentGraphLM(settings['model_id'],settings['revision'],local_model_path=settings['local_model_path'],max_pixels=contract.image_side**2)
    model=RelationalFeatureAutoencoder(controller,reset_vocabulary(settings),contract,settings['adapter_rank'],settings['context_limit'])
    if settings['gradient_checkpointing']:model.enable_checkpointing()
    result=workload_benchmark(model,selection['splits']['train'],selection['families']['train'],output,settings)
    atomic_json(output/'diagnostic_runtime.json',{'seconds':time.monotonic()-started,'stage':'completed'})
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':benchmark(json.loads(CONFIG.read_text()))

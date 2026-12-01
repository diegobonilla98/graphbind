from pathlib import Path
import json
import time
import torch
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder
from graphbind.relational_data import reset_vocabulary
from graphbind.relational_features import NativeFeatureContract,NativeFeatureRecord
from graphbind.relational_optimization import make_optimizer,warmstart_update
from graphbind.schema import Edge,Node,SceneGraph

CONFIG=Path(__file__).resolve().parents[1]/'configs/relational_reset.json'


def check(settings: dict) -> dict:
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed']);torch.set_float32_matmul_precision('high')
    output=Path(settings['output_dir']);contract=NativeFeatureContract()
    controller=LatentGraphLM(settings['model_id'],settings['revision'],local_model_path=settings['local_model_path'],max_pixels=contract.image_side**2)
    model=RelationalFeatureAutoencoder(controller,reset_vocabulary(settings),contract,settings['adapter_rank'],settings['context_limit'])
    model.enable_checkpointing();record=NativeFeatureRecord.load(output/'preflight_features.pt',contract)
    graph=SceneGraph(nodes=[Node(id=str(i),label='unknow') for i in range(703)],
        edges=[Edge(source=str(i),target=str(i+1),predicate='part of') for i in range(0,702,2)])
    tokens=len(controller.processor.tokenizer.encode(canonical_graph_json(graph),add_special_tokens=False))
    optimizer=make_optimizer(model,'spatial','graph',settings['learning_rate'],settings['head_learning_rate'])
    started=time.monotonic();metric=warmstart_update(model,record,graph,'spatial','graph',optimizer);torch.cuda.synchronize()
    result={'status':'passed','native_gb10':True,'nodes':703,'edges':351,'complete_graph_tokens':tokens,
        'graph_truncation':False,'gradient_checkpointing':True,'seconds':time.monotonic()-started,
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'metric':metric,
        'scope':'Separate native full-graph reconstructor forward/backward/optimizer memory stress with an actual frozen image-feature target. Uniform unknow fixture, not a learning cohort, parser test or graph-fidelity result. No stress weights reused.'}
    atomic_json(output/'native_capacity.json',result);print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':check(json.loads(CONFIG.read_text()))

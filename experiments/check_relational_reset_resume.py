from pathlib import Path
import json
import os
import time
import torch
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.latent_graph_policy import GraphPolicyTrace
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder, load_reset_checkpoint, save_reset_checkpoint
from graphbind.relational_data import reset_vocabulary
from graphbind.relational_features import NativeFeatureContract, NativeFeatureRecord
from graphbind.relational_optimization import joint_update, make_optimizer
from graphbind.schema import Edge, Node, SceneGraph

CONFIG=Path(__file__).resolve().parents[1]/'configs/relational_reset.json'


def check(settings: dict) -> dict:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
    output=Path(settings['output_dir']);contract=NativeFeatureContract()
    record=NativeFeatureRecord.load(output/'preflight_features.pt',contract)
    controller=LatentGraphLM(settings['model_id'],settings['revision'],local_model_path=settings['local_model_path'],max_pixels=contract.image_side**2)
    model=RelationalFeatureAutoencoder(controller,reset_vocabulary(settings),contract,settings['adapter_rank'],settings['context_limit'])
    model.enable_checkpointing()
    arm='spatial';target=record.values(arm).cuda().clone()
    model.set_statistics(arm,torch.zeros_like(target),target.square().mean((1,2),keepdim=True).clamp_min(.01))
    model.snapshot_reference(arm)
    optimizers={name:make_optimizer(model,arm,name,settings['joint_learning_rate']) for name in ['parser','graph']}
    schema={'type':'object','properties':{'predicate':{'type':'string','enum':['left of','right of']}},
            'required':['predicate'],'additionalProperties':False}
    latents=controller.retask(record.parser_latents(arm),'Choose a direction for a bounded graph-policy integration check. Return only JSON {"predicate":"left of"} or {"predicate":"right of"}.')
    def sample():
        with model.adapter('spatial_parser'):
            was_training=model.base.model.language_model.training;model.base.model.language_model.eval()
            try:text,tokens=controller.generate_text(latents,sample=True,temperature=1.,token_budget=128,chunk_tokens=128,output_schema=schema)
            finally:model.base.model.language_model.train(was_training)
        graph=SceneGraph(nodes=[Node(id='a',label='person',attributes=['red']),Node(id='b',label='person',attributes=['blue'])],
                         edges=[Edge(source='a',target='b',predicate=json.loads(text)['predicate'])])
        return graph,GraphPolicyTrace(latents,tokens,schema,1.,True)
    def update():
        return joint_update(model,record,arm,optimizers['parser'],optimizers['graph'],4,settings['reference_kl_weight'],1.,128,sampler=sample)
    started=time.monotonic();first=update()
    path=output/'native_stochastic_resume.pt'
    save_reset_checkpoint(path,model,{'integration_only':True},optimizers)
    second=update();expected=model.learned_state()
    load_reset_checkpoint(path,model,optimizers,True)
    resumed=update();actual=model.learned_state()
    difference=max(float((expected[k]-actual[k]).abs().max()) for k in expected)
    trajectories_equal=second['graphs']==resumed['graphs']
    if difference!=0 or not trajectories_equal:raise ValueError(f'Native sampled optimizer resume differs: {difference}, same_graphs={trajectories_equal}')
    if first['decoder_gradient_norm']<=0 or max(first['actor_gradient_norm'],second['actor_gradient_norm'])<=0:
        raise ValueError('Native joint update did not produce actor and decoder gradients')
    result={'status':'passed','native_gb10':True,'seconds':time.monotonic()-started,
        'max_parameter_difference':difference,'identical_sampled_graph_trajectories':trajectories_equal,
        'first_update':first,'second_update':second,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'scope':'Actual Qwen native image-feature package, full graph-only reconstructor and four independently sampled bounded direction trajectories. Includes both optimizer states, RNG, semantic reference, checkpointed backward and native grammar-normalized sequence KL. Fixed two-node inventory is an engineering fixture, not scene-graph fidelity or a production parser benchmark. No performance checkpoint is changed.'}
    atomic_json(output/'native_stochastic_resume.json',result);print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':check(json.loads(CONFIG.read_text()))

from pathlib import Path
import json
import os
import time
import torch
from graphbind.concept_autoencoder import load_concept_autoencoder
from graphbind.image_data import atomic_json
from experiments.train_context_graph_decoder import source_rows

CONFIG = Path(__file__).resolve().parents[1] / 'configs/concept_autoencoder_pilot.json'


def check(settings: dict) -> dict:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    torch.manual_seed(settings['seed'])
    output=Path(settings['output_dir']);model,payload=load_concept_autoencoder(output/'best.pt','cuda')
    rows=source_rows(settings)['train']
    all_z=torch.stack([r['target'] for r in rows]).cuda();variance=all_z.var(0,unbiased=False).mean();batch=all_z[:32]
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=0.)
    def update():
        optimizer.zero_grad(set_to_none=True)
        loss,metrics=model.joint_loss(batch,variance,2,settings['reference_kl_weight'])
        loss.backward()
        actor=float(model.encoder_b.weight.grad.norm());decoder=float(model.decoder.weight.grad.norm())
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        return metrics,actor,decoder
    started=time.monotonic();metrics,actor,decoder=update();torch.cuda.synchronize();seconds=time.monotonic()-started
    path=output/'native_resume.pt'
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all()},path)
    update();expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    restored=torch.load(path,weights_only=True,map_location='cpu')
    model.load_state_dict(restored['model']);optimizer.load_state_dict(restored['optimizer'])
    torch.set_rng_state(restored['torch_rng']);torch.cuda.set_rng_state_all(restored['cuda_rng']);update()
    difference=max(float((expected[k].to(v.device)-v).abs().max()) for k,v in model.state_dict().items())
    if min(actor,decoder)<=0 or difference!=0:
        raise ValueError('Native concept-policy reconstruction gradient/resume check failed')
    with torch.no_grad():
        ids=model.choose(model.scores(batch),False);graph=model.graph(ids[0].cpu())
        through_json=model.reconstruct_graph(type(graph).model_validate_json(graph.model_dump_json()))
        fast=model.decode_symbols(ids[:1])[0]
        boundary=float((fast-through_json).abs().max())
    if boundary!=0:raise ValueError('Fast label lookup differs from strict JSON graph reconstruction')
    result={'native_gb10':True,'batch':len(batch),'concept_budget':model.budget,'actor_gradient_norm':actor,
        'decoder_gradient_norm':decoder,'full_stochastic_optimizer_resume_max_parameter_difference':difference,
        'json_fast_path_max_abs':boundary,'joint_step_seconds':seconds,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'metrics':metrics,'scope':'Full sampled PL concept graph -> graph-only decoder -> SAME frozen SigLIP input-vector target. Independent-sample reconstruction MSE plus KL; no graph supervision. Native check leaves selected performance checkpoints unchanged.'}
    atomic_json(output/'native_validation.json',result);print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':check(json.loads(CONFIG.read_text()))

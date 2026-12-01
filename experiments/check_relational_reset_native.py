from pathlib import Path
import json
import os
import time
import torch
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM, registered_coco_pixels
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder
from graphbind.relational_features import NativeFeatureContract, NativeFeatureRecord, extract_native_features
from graphbind.relational_data import reset_vocabulary
from graphbind.schema import SceneGraph
from graphbind.backbones import SigLIP2Backbone
from graphbind.config import ModelConfig
from PIL import Image

CONFIG = Path(__file__).resolve().parents[1] / 'configs/relational_reset.json'


def check(settings: dict) -> dict:
    overall_started=time.monotonic()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(settings['cpu_threads'])
    torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    output=Path(settings['output_dir']);output.mkdir(parents=True,exist_ok=True)
    contract=NativeFeatureContract()
    controller=LatentGraphLM(settings['model_id'],settings['revision'],local_model_path=settings['local_model_path'],
        max_pixels=contract.image_side**2)
    selection=json.loads((Path(settings['preflight_source_run'])/'selection.json').read_text())['splits']['train']
    source=next(row for row in selection if row['example']['provenance']['dataset']=='gqa')
    row=source['example'];path=registered_coco_pixels(row['image_path'],source['image_sha256'],output/'pixels')
    record=extract_native_features(controller,path,contract)
    record.save(output/'preflight_features.pt');record=NativeFeatureRecord.load(output/'preflight_features.pt',contract)
    vocabulary=reset_vocabulary(settings)
    model=RelationalFeatureAutoencoder(controller,vocabulary,contract,settings['adapter_rank'],settings['context_limit'])
    graph=SceneGraph.model_validate(row['graph']);measurements={}
    for arm in ('pooled','spatial'):
        target=record.values(arm).to(controller.device).clone()
        model.set_statistics(arm,target,torch.ones(4,1,1,device=controller.device))
        for purpose in ('parser','graph'):
            optimizer=torch.optim.AdamW(model.parameters_for(arm,purpose),lr=settings['learning_rate'],weight_decay=0.)
            started=time.monotonic()
            with model.adapter(f'{arm}_{purpose}'):
                optimizer.zero_grad(set_to_none=True)
                loss=(model.supervised_parser_loss(record,graph,arm) if purpose=='parser'
                    else model.normalized_mse(model.reconstruct(graph,arm),target,arm))
                loss.backward()
                norm=float(torch.nn.utils.clip_grad_norm_(model.parameters_for(arm,purpose),1.,error_if_nonfinite=True))
                optimizer.step()
            torch.cuda.synchronize()
            if norm<=0:raise ValueError(f'Native {arm}/{purpose} has no learning signal')
            measurements[f'{arm}_{purpose}']={'loss':float(loss.detach()),'gradient_norm':norm,'seconds':time.monotonic()-started}
        with torch.no_grad():
            correct=model.reconstruct(graph,arm)
            ids={node.id:f'arbitrary_{i}' for i,node in enumerate(reversed(graph.nodes))}
            renamed=SceneGraph(nodes=[n.model_copy(update={'id':ids[n.id]}) for n in reversed(graph.nodes)],
                edges=[e.model_copy(update={'source':ids[e.source],'target':ids[e.target]}) for e in reversed(graph.edges)])
            restored=SceneGraph.model_validate_json(canonical_graph_json(graph))
            error=max(float((correct-model.reconstruct(renamed,arm)).abs().max()),
                      float((correct-model.reconstruct(restored,arm)).abs().max()))
            controlled=NativeFeatureRecord(torch.zeros_like(record.levels),record.latents.controlled('zero'),
                record.image_sha256,record.contract_checksum)
            model.supervised_parser_loss(controlled,graph,arm)
            error=max(error,float((correct-model.reconstruct(graph,arm)).abs().max()))
            if error!=0:raise ValueError(f'Native graph reconstruction depends on serialization: {error}')
            measurements[f'{arm}_invariance_max_abs']=error
    default=SigLIP2Backbone(ModelConfig(backbone='siglip2',backbone_tuning='frozen',
        backbone_revision='dd658faac399427308559e2c3ac1e99cbe43845d')).cuda().eval()
    with Image.open(path) as picture:
        image_inputs={k:v.cuda() for k,v in default.prepare_images([picture.convert('RGB')]).items()}
    text_inputs={k:v.cuda() for k,v in default.prepare_text(['A photograph of a scene.']).items()}
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        default_image=default.image(image_inputs).pooled;default_text=default.text(text_inputs).pooled
    if not torch.isfinite(default_image).all() or not torch.isfinite(default_text).all():
        raise ValueError('Actual default pretrained real-image/caption adapter returned nonfinite features')
    result={'status':'passed','native_gb10':True,'contract':model.checkpoint_identity(),
        'measurements':measurements,'nodes':len(graph.nodes),'edges':len(graph.edges),
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'default_siglip_real_image_caption':True,'seconds_total':time.monotonic()-overall_started,
        'scope':'Native real-image frozen Qwen features, parser supervised optimizer steps and complete graph-to-SAME-feature optimizer steps, both arms. Not held-out graph fidelity; stochastic joint resume is a separate check.'}
    atomic_json(output/'native_preflight.json',result)
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':
    check(json.loads(CONFIG.read_text()))

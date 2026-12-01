"""Restore a sustained GraphBind checkpoint and reconstruct from an image or graph."""
import argparse
from pathlib import Path

import torch

from experiments.train_nla_spatial_joint import CALIBRATION, MODEL_CONFIG, SOURCE, read
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM, parse_graph_json
from graphbind.nla_graph import NativeGraphNLA, compact_graph, parse_message
from graphbind.nla_native_decoder import DECODER_BANKS, NativeSpatialDecoder
from graphbind.relational_features import NativeFeatureContract, extract_native_features


@torch.inference_mode()
def infer(checkpoint, out, image=None, graph=None, device='cuda'):
    torch.set_num_threads(6)
    data = torch.load(checkpoint,weights_only=True,map_location='cpu',mmap=True)
    identity=data['identity']
    provenance=identity['<settings>']
    if image_sha256(SOURCE)!=provenance['initial_decoder_sha256'] or image_sha256(CALIBRATION)!=provenance['calibration_sha256']:
        raise ValueError('Frozen decoder initialization changed since checkpoint')
    contract=NativeFeatureContract()
    if identity['native']!=contract.fingerprint():
        raise ValueError('Checkpoint belongs to a different visual feature contract')
    settings=provenance['settings']
    controller=LatentGraphLM(contract.model_id,contract.revision,device=device,max_pixels=contract.image_side**2,
                            local_model_path=read(MODEL_CONFIG)['local_model_path'])
    stats_path=checkpoint.parent/'train_stats.pt'
    if image_sha256(stats_path)!=identity['training_stats_sha256']:
        raise ValueError('Checkpoint training target statistics changed')
    stats=torch.load(stats_path,weights_only=True,map_location='cpu')
    mean=stats['mean']
    context=settings.get('context_target')
    if context:
        from experiments.study_graph_representations import graph_tokens, image_vectors
        from graphbind.nla_contextual import ContextualDecoder, ContextualGraphNLA
        parser=ContextualGraphNLA(controller,settings['rank'],settings['wire'],context['layer'],
                                  context['slots'],graph_tokens,image_vectors,stats['input_scale'])
        decoder=ContextualDecoder(parser,mean,stats['alignment'])
        if image is not None and context.get('visual_bridge'):
            from experiments.train_nla_spatial_joint import CACHE, ROOT
            from graphbind.relational_evaluation import feature_for
            bridge=ROOT/context['visual_bridge']
            if image_sha256(bridge)!=provenance['visual_bridge_sha256']:
                raise ValueError('Frozen visual adapter differs from its checkpoint')
            sample=read(checkpoint.parent/'selection.json')['train'][0]
            template=controller.retask(feature_for(sample,CACHE,contract).latents,parser.prompt)
            parser.install_bridge(torch.load(bridge,weights_only=True,map_location='cpu',mmap=True),template)
    else:
        parser=NativeGraphNLA(controller,rank=settings['rank'],wire=settings['wire'],decoder_banks=DECODER_BANKS)
        source=torch.load(SOURCE,weights_only=True,map_location='cpu',mmap=True)
        cal=torch.load(CALIBRATION,weights_only=True,map_location='cpu')
        decoder=NativeSpatialDecoder(parser,contract,source['learned'],cal,mean,
                                     cross_width=settings.get('decoder_cross_width',0))
    decoder.restore(data['decoder'])
    for p,x in zip(parser.parameters(),data['actor'],strict=True):
        p.copy_(x)
    out.mkdir(parents=True,exist_ok=False)
    info={'step':data['step'],'native_contract':contract.fingerprint()}
    if image is not None:
        native=extract_native_features(controller,image,contract)
        latents=list(parser.visual_targets([native])) if context else [parser.latents(native)]
        attempt,=parser.sample(latents,settings['cap'],settings['temperature'],greedy=True)
        code=parser.message(attempt)
        info.update({'raw':attempt.text,'failure':attempt.failure,'image_sha256':native.image_sha256})
    else:
        text=graph.read_text()
        data=read(graph)
        if isinstance(data,dict) and 'message' in data and isinstance(data['message'],str):
            message=parse_message(data['message'])
        elif isinstance(data,dict) and set(data)=={'n','e'}:
            message=parse_message(text)
        else:
            message=parse_graph_json(text)
        code=compact_graph(message)
    info['message']=code
    atomic_json(out/'graph.json',info)
    prediction=decoder.mean if code is None else decoder.decode([decoder.tokens_for(code)],'spatial_joint')[0]
    assert prediction.shape==mean.shape and bool(prediction.isfinite().all())
    torch.save({'features':prediction.cpu(),'step':info['step'],'native_contract':contract.fingerprint()},
               out/'reconstructed_features.pt')
    if image is not None:
        target=latents[0].float() if context else native.levels[0].float()
        info['raw_mse']=float((prediction.cpu()-target).square().mean())
        atomic_json(out/'graph.json',info)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('checkpoint',type=Path)
    cli.add_argument('out',type=Path)
    inp=cli.add_mutually_exclusive_group(required=True)
    inp.add_argument('--image',type=Path)
    inp.add_argument('--graph',type=Path)
    cli.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    infer(**vars(cli.parse_args()))

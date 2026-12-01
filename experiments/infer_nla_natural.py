"""Reconstruct frozen activations from one readable graph or one registered image."""
import argparse
import json
from pathlib import Path

import torch

from experiments.train_nla_natural import CACHE, ROOT, Reconstructor
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.nla_graph import NativeGraphNLA, compact_graph, parse_message
from graphbind.relational_features import NativeFeatureContract, NativeFeatureRecord, extract_native_features


@torch.no_grad()
def restore(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location='cpu', mmap=True)
    settings = checkpoint['settings']
    contract = NativeFeatureContract()
    if contract.fingerprint() != checkpoint['contract']:
        raise ValueError('Checkpoint uses a different frozen feature contract')
    settings_old = json.loads((ROOT/'configs/relational_reset.json').read_text())
    controller = LatentGraphLM(contract.model_id, contract.revision, device=device,
                               local_model_path=settings_old['local_model_path'])
    model = NativeGraphNLA(controller, settings['rank'], settings['mode'], settings['target'], settings.get('wire','json'))
    if checkpoint.get('prompt', model.prompt) != model.prompt or checkpoint.get(
            'decoder_prompt', model.reconstruction_instruction) != model.reconstruction_instruction:
        raise ValueError('Checkpoint uses a different graph-generation or reconstruction prompt')
    if 'actor' in checkpoint:
        for param, value in zip(model.parameters(), checkpoint['actor'], strict=True):
            param.copy_(value)
    state = checkpoint.get('decoder_joint', checkpoint['decoder_initial'])
    decoder = Reconstructor(state['center'], state['weight'], state['bias']).requires_grad_(False)
    return model, decoder, checkpoint, contract


@torch.no_grad()
def run(args):
    model, decoder, checkpoint, contract = restore(args.checkpoint, args.device)
    if args.message:
        raw = args.message.read_text()
        if model.mode == 'graph':
            message = compact_graph(parse_message(raw))
        else:
            message = ' '.join(raw.split())
        target = None
    else:
        if args.cache_sha256:
            features = NativeFeatureRecord.load(CACHE/'native_features'/f'{args.cache_sha256}.pt', contract)
            if features.image_sha256 != args.cache_sha256:
                raise ValueError('Cache content is registered under a different image hash')
        else:
            features = extract_native_features(model.controller, args.image, contract)
        settings = checkpoint['settings']
        target = model.target_field(features).float()
        (attempt,) = model.sample([model.latents(features)], settings['cap'], settings['temperature'], greedy=True)
        raw, message = attempt.text, model.message(attempt)
        if message is None:
            atomic_json(args.output/'result.json', {'raw': raw, 'failure': attempt.failure})
            return
    coordinates = decoder(model.embed([message]))[0]
    y = checkpoint['target_mean'] + checkpoint['target_scale'] * (coordinates @ checkpoint['target_basis'])
    shape = (contract.tokens, contract.channels)
    if checkpoint['settings']['target'] == 'all':
        shape = (len(contract.levels), *shape)
    shape = tuple(checkpoint.get('target_shape', shape))
    y = y.reshape(shape)
    torch.save(y, args.output/'reconstructed.pt')
    result = {'message': message, 'raw': raw, 'shape': list(shape), 'checkpoint': str(args.checkpoint)}
    if target is not None:
        result['mse'] = float((target-y).square().mean())
        result['mse_train_mean'] = float((target.flatten()-checkpoint['target_mean']).square().mean())
    atomic_json(args.output/'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--image', type=Path)
    inputs.add_argument('--message', type=Path)
    inputs.add_argument('--cache-sha256')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run(args)

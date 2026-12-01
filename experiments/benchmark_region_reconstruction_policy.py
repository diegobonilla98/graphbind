from pathlib import Path
import json
import torch
from graphbind.image_data import atomic_json
from graphbind.region_pretraining_data import FrozenGraphFacts, initialize_region_semantics
from graphbind.region_training import joint_region_objective, load_region_checkpoint, load_row

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/region_pretraining_pilot.json'
PREFLIGHT = ROOT / 'runs/region_pretraining_preflight_20261103'


def benchmark_reconstruction_policy():
    torch.set_num_threads(4)
    torch.manual_seed(106)
    settings = json.loads(CONFIG.read_text())
    settings.update(output_dir=str(PREFLIGHT), continued_graph_weight=0., reference_kl_weight=0.)
    vocabulary, _, backbone = initialize_region_semantics(settings)
    parser, decoder, payload = load_region_checkpoint(PREFLIGHT / 'preflight/joint_resume.pt', 'cuda')
    reference, _, _ = load_region_checkpoint(PREFLIGHT / 'preflight/joint_resume.pt', 'cuda')
    reference.load_state_dict(payload['reference'])
    reference.requires_grad_(False).eval()
    priors = torch.load(PREFLIGHT / 'pu_priors.pt', weights_only=True)['priors']
    priors = {mode: {source: {key: value.cuda() for key, value in values.items()} for source, values in sources.items()} for mode, sources in priors.items()}
    manifest = json.loads((PREFLIGHT / 'cache_manifest.json').read_text())['splits']
    row = load_row(manifest['train'][0])
    targets = torch.stack([torch.load(p, weights_only=True)['target'] for p in manifest['train']]).cuda()
    variance = (targets - targets.mean(0)).square().mean()
    facts = FrozenGraphFacts(backbone, PREFLIGHT / 'graph_facts.pt', settings['siglip_revision'])
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss, metrics = joint_region_objective(parser, decoder, reference, row, facts, variance, priors, settings)
    loss.backward()
    result = {'continued_graph_weight': 0., 'reference_kl_weight': 0., 'inventory_nodes': len(row['training_features']),
        'object_policy_gradient_norm': float(parser.object_residual.weight.grad.norm()),
        'attribute_policy_gradient_norm': float(parser.attribute_head.weight.grad.norm()),
        'relation_policy_gradient_norm': float(parser.relation_head[-1].weight.grad.norm()),
        'decoder_gradient_norm': float(decoder.semantic_readout.weight.grad.norm()), 'metrics': metrics,
        'scope': 'Native GB10/BF16 reconstruction-only REINFORCE gradient through actual pretrained cached image-region features and strict discrete graph. No graph-supervision or KL gradient can explain these gradients. A mechanism check, not a learning benchmark.'}
    if min(result[k] for k in ['object_policy_gradient_norm', 'attribute_policy_gradient_norm', 'relation_policy_gradient_norm', 'decoder_gradient_norm']) <= 0:
        raise ValueError('Reconstruction-only graph-policy gradient check failed')
    facts.save()
    atomic_json(PREFLIGHT / 'preflight/reconstruction_only_policy.json', result)
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    benchmark_reconstruction_policy()

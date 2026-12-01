from pathlib import Path
from types import SimpleNamespace
import os
import torch
from graphbind.autoencoder import ImageGraphAutoencoder, autoencoder_objective
from graphbind.autoencoder_training import AutoencoderTrainConfig, load_autoencoder, save_autoencoder
from graphbind.checkpoint import restore_rng
from graphbind.config import ModelConfig
from graphbind.discrete import GraphBatch
from graphbind.image_data import atomic_json
from graphbind.order_policy import sample_ordered_policy
from graphbind.schema import Vocabulary

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'runs/order_policy_validation_20261103'


def benchmark_order_policy() -> dict:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(37)
    OUTPUT.mkdir(exist_ok=True)
    vocabulary = Vocabulary(('<null>', '<unknown>', 'cat', 'dog'), ('red', 'blue'), ('left of', 'right of', 'above', 'below', 'near'))
    config = ModelConfig(backbone='tiny', backbone_tuning='frozen', parser_kind='spatial_order', spatial_order_scale=1.,
        max_nodes=8, dim=32, heads=4, parser_layers=1, graph_layers=1, output_dim=32, semantic_initialization=False)
    model = ImageGraphAutoencoder(config, vocabulary, 12).cuda()
    model.parser.presence_head.bias.data.fill_(4.)
    model.anchor_parser()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0005, fused=True)
    batch = {'tokens': torch.randn(1, 16, 12, device='cuda'), 'padding': torch.zeros(1, 16, dtype=torch.bool, device='cuda'),
        'target': torch.randn(1, 12, device='cuda'), 'examples': [SimpleNamespace(graph=None)]}
    def update(current, opt):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, metrics = autoencoder_objective(current, batch, 'joint', torch.tensor(1., device='cuda'), graph_weight=0., samples=4)
        loss.backward()
        actor = float(current.parser.order_head.weight.grad.norm())
        decoder = float(current.reconstructor.weight.grad.norm())
        opt.step()
        return {**metrics, 'actor_order_gradient_norm': actor, 'decoder_gradient_norm': decoder}
    metrics = update(model, optimizer)
    training = AutoencoderTrainConfig(model=config, input_kind='tokens', decoder_epochs=0, parser_epochs=1, joint_epochs=1)
    save_autoencoder(OUTPUT / 'resume.pt', model, training, optimizer, 1, 1, 0., torch.zeros(12), torch.tensor(1.),
        'correlated_policy_preflight', {'source': 'synthetic frozen feature contract'}, 'synthetic')
    update(model, optimizer)
    expected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    restored, payload = load_autoencoder(OUTPUT / 'resume.pt', 'cuda')
    resumed = torch.optim.AdamW([p for p in restored.parameters() if p.requires_grad], lr=.0005, fused=True)
    resumed.load_state_dict(payload['optimizer'])
    restore_rng(payload)
    resumed_metrics = update(restored, resumed)
    difference = max(float((expected[k] - v.detach().cpu()).abs().max()) for k, v in restored.state_dict().items())
    if difference != 0:
        raise ValueError(f'Correlated-policy exact CUDA continuation failed: {difference}')
    prediction = restored.predict(batch['tokens'], batch['padding'])
    graph, _, _ = sample_ordered_policy(prediction)
    graph.validate_discrete()
    rebuilt = GraphBatch.from_graphs(graph.to_graphs(vocabulary), vocabulary, config.max_nodes, 'cuda')
    torch.set_float32_matmul_precision('highest')
    with torch.no_grad():
        a, b = restored.decode_graph(graph), restored.decode_graph(rebuilt)
        c = restored.decode_graph(graph.permute(torch.arange(7, -1, -1, device='cuda')))
    report = {'initial_metrics': metrics, 'resumed_metrics': resumed_metrics, 'exact_resume_max_parameter_difference': difference,
        'json_roundtrip_max_abs': float((a - b).abs().max()), 'permutation_max_abs': float((a - c).abs().max()),
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'scope': 'Real GB10 BF16 forward/backward and exact stochastic optimizer continuation on synthetic frozen feature tensors. Not real-image joint training or graph-fidelity evidence.'}
    atomic_json(OUTPUT / 'result.json', report)
    print(report)
    return report


if __name__ == '__main__':
    benchmark_order_policy()

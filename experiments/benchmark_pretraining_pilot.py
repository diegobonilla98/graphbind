from pathlib import Path
import gc
import json
import os
import time
import torch
from graphbind.autoencoder_training import load_autoencoder
from graphbind.checkpoint import restore_rng
from graphbind.features import FeatureDataset
from graphbind.image_data import atomic_json
from graphbind.pretraining_pilot import checkpoint_pilot, make_pilot_model, objective_step, prepare_pilot, ram_snapshot
from graphbind.schema import Vocabulary

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/pretraining_pilot.json'
CHUNKS = [704, 8, 16, 32, 64]
MEASURED_STEPS = 3
CPU_THREADS = 4


def benchmark():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(CPU_THREADS)
    torch.set_float32_matmul_precision('high')
    settings = json.loads(CONFIG.read_text())
    selection = prepare_pilot(settings)
    output = Path(settings['output_dir']) / 'preflight'
    output.mkdir(exist_ok=True)
    train = FeatureDataset(Path(settings['output_dir']) / 'train.jsonl', settings.get('input_kind', 'pooled'))
    vocabulary = Vocabulary.load(Path(settings['data_dir']) / 'vocabulary.json')
    largest = max(range(len(train)), key=lambda i: len(train.examples[i].graph.nodes))
    row = train[largest]
    measurements = []
    for chunk in CHUNKS:
        model, prior = make_pilot_model(settings, train, vocabulary)
        optimizer = torch.optim.AdamW(model.parser.parameters(), lr=settings['learning_rate'], fused=True)
        checkpoint_rows = chunk != settings['model']['max_nodes']
        objective_step(model, prior, row, settings, optimizer, chunk, checkpoint_rows)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        seconds = []
        for _ in range(MEASURED_STEPS):
            began = time.monotonic()
            metrics = objective_step(model, prior, row, settings, optimizer, chunk, checkpoint_rows)
            torch.cuda.synchronize()
            seconds.append(time.monotonic() - began)
        report = {'chunk_rows': chunk, 'checkpoint_rows': checkpoint_rows, 'step_seconds': sum(seconds) / len(seconds),
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
            'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30, 'source_id': row['example'].id,
            'nodes': len(row['example'].graph.nodes), 'edges': len(row['example'].graph.edges),
            'metrics': metrics, **ram_snapshot()}
        measurements.append(report)
        atomic_json(output / 'memory_throughput.json', {'measurements': measurements, 'scope': 'Same seed/model/data/BF16/optimizer steps; one warmup then three measured steps per variant'})
        print(json.dumps(report), flush=True)
        del optimizer, model
        gc.collect()
        torch.cuda.empty_cache()
    streamed = [r for r in measurements if r['checkpoint_rows']]
    fastest = min(streamed, key=lambda r: r['step_seconds'])
    settings['chunk_rows'] = fastest['chunk_rows']
    CONFIG.write_text(json.dumps(settings, indent=2) + '\n')
    model, prior = make_pilot_model(settings, train, vocabulary)
    optimizer = torch.optim.AdamW(model.parser.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'], fused=True)
    objective_step(model, prior, row, settings, optimizer)
    checkpoint_pilot(output / 'resume.pt', model, optimizer, settings, 1, 1, 1., train, 'bounded_resume_diagnostic')
    objective_step(model, prior, row, settings, optimizer)
    expected = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    resumed, payload = load_autoencoder(output / 'resume.pt', 'cuda')
    resumed_optimizer = torch.optim.AdamW(resumed.parser.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'], fused=True)
    resumed_optimizer.load_state_dict(payload['optimizer'])
    restore_rng(payload)
    objective_step(resumed, prior, row, settings, resumed_optimizer)
    maximum = max(float((expected[k] - t.detach().cpu()).abs().max()) for k, t in resumed.state_dict().items())
    if maximum != 0:
        raise ValueError(f'Exact GPU optimizer resume diagnostic failed: {maximum}')
    atomic_json(output / 'resume_validation.json', {'exact_parameter_max_abs_difference': maximum, 'source_id': row['example'].id,
        'graph_nodes': len(row['example'].graph.nodes), 'graph_edges': len(row['example'].graph.edges),
        'all_annotation_nodes_and_edges_processed': True, 'selected_chunk_rows': fastest['chunk_rows'],
        'selection': selection, 'device': torch.cuda.get_device_name(), 'torch': str(torch.__version__)})
    print(json.dumps({'resume_max_abs_difference': maximum, 'selected_chunk_rows': fastest['chunk_rows']}), flush=True)


if __name__ == '__main__':
    benchmark()

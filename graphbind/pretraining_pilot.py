from collections import defaultdict
from pathlib import Path
import hashlib
import json
import math
import os
import random
import re
import shlex
import time
import torch
import matplotlib.pyplot as plt
from telegram_training_helper import TelegramBot
from .autoencoder import ImageGraphAutoencoder
from .autoencoder_training import AutoencoderTrainConfig, initialize_curriculum_stage, load_autoencoder, save_autoencoder
from .backbones import TokenBatch
from .checkpoint import restore_rng
from .config import ModelConfig
from .features import FeatureDataset, write_feature_manifest
from .image_data import atomic_json, image_sha256, validate_image_graph
from .partial_pretraining import SymbolPrior, initialize_symbol_prior, partial_objective
from .schema import Vocabulary


def telegram_credentials(path: Path = Path('/home/boni/.config/minestudio/telegram.env')) -> dict:
    values = {name: os.environ.get(name, '') for name in ['TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID']}
    if not all(values.values()) and path.exists():
        for line in path.read_text().splitlines():
            match = re.match(r'\s*(?:(?:export|declare\s+-x)\s+)?(TELEGRAM_BOT_TOKEN|TELEGRAM_CHAT_ID)=(.*)$', line)
            if match and not values[match[1]]:
                parsed = shlex.split(match[2], comments=True)
                if len(parsed) == 1:
                    values[match[1]] = parsed[0]
    if not all(values.values()):
        raise ValueError('Existing Telegram configuration is incomplete; supply TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID')
    return {'bot_token': values['TELEGRAM_BOT_TOKEN'], 'chat_id': values['TELEGRAM_CHAT_ID']}


class PilotNotifications:
    def __init__(self, output: Path, enabled: bool):
        self.output = output
        self.bot = TelegramBot(**telegram_credentials(), poll_updates=False, enable_terminal_commands=False) if enabled else None

    def send(self, message: str, photo: Path | None = None):
        if self.bot is None:
            return
        try:
            result = self.bot.send_message(message, photo=str(photo) if photo else None)
            receipt = {'time': time.time(), 'ok': result.get('ok'), 'message_id': result.get('result', {}).get('message_id')}
        except Exception as error:
            receipt = {'time': time.time(), 'ok': False, 'error_type': type(error).__name__}
        with (self.output / 'telegram_receipts.jsonl').open('a') as handle:
            handle.write(json.dumps(receipt) + '\n')

    def close(self):
        if self.bot is not None:
            self.bot.stop()


def prepare_pilot(settings: dict) -> dict:
    output = Path(settings['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    root = Path(settings['data_dir'])
    feature_root = Path(settings.get('feature_dir', root / 'features'))
    identity = {k: settings[k] for k in ['data_dir', 'seed', 'records_per_source', 'validation_per_source', 'stress_per_source']}
    identity['source_manifests'] = {s: image_sha256(feature_root / f'{s}.jsonl') for s in ['train', 'val']}
    identity['vocabulary'] = image_sha256(root / 'vocabulary.json')
    path = output / 'selection.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['identity'] != identity:
            raise ValueError('Pilot selection changed; select a new output directory')
        return saved
    result = {'identity': identity, 'splits': {}}
    for split, quota in [('train', settings['records_per_source']), ('val', settings['validation_per_source'])]:
        pools = defaultdict(list)
        for line in (feature_root / f'{split}.jsonl').open():
            record = json.loads(line)
            pools[record['example']['provenance']['dataset']].append(record)
        chosen = []
        for source in ['gqa', 'paco', 'psg']:
            pool = pools[source]
            stressed = sorted(pool, key=lambda r: (-len(r['example']['graph']['nodes']), r['example']['id']))[:settings['stress_per_source']]
            used = {r['example']['id'] for r in stressed}
            ranked = sorted((r for r in pool if r['example']['id'] not in used),
                key=lambda r: hashlib.sha256(f"{settings['seed']}:{r['example']['id']}".encode()).hexdigest())
            if len(pool) < quota or settings['stress_per_source'] > quota:
                raise ValueError('Source quota or stress selection is invalid')
            chosen.extend(stressed + ranked[:quota - len(stressed)])
        write_feature_manifest(output / f'{split}.jsonl', chosen)
        result['splits'][split] = {'records': len(chosen), 'ids': [r['example']['id'] for r in chosen],
            'nodes': sum(len(r['example']['graph']['nodes']) for r in chosen),
            'edges': sum(len(r['example']['graph']['edges']) for r in chosen),
            'max_nodes': max(len(r['example']['graph']['nodes']) for r in chosen)}
    atomic_json(path, result)
    return result


def make_pilot_model(settings: dict, dataset: FeatureDataset, vocabulary: Vocabulary):
    torch.manual_seed(settings['seed'])
    random.seed(settings['seed'])
    model = ImageGraphAutoencoder(ModelConfig(**settings['model']), vocabulary, len(dataset[0]['target'])).to(settings['device'])
    if settings.get('query_initialization_std'):
        with torch.no_grad():
            torch.nn.init.normal_(model.parser.queries, std=settings['query_initialization_std'])
    prior = SymbolPrior(**settings['prior'])
    initialize_symbol_prior(model.parser, vocabulary, prior)
    model.anchor_parser()
    return model, prior


def pilot_batch(row: dict, device: str) -> TokenBatch:
    tokens = row['tokens'].unsqueeze(0).to(device)
    padding = row['padding'].unsqueeze(0).to(device)
    return TokenBatch(tokens, padding, tokens[:, 0])


def objective_step(model, prior, row, settings, optimizer=None, chunk_rows=None, checkpoint_rows=True):
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    with torch.autocast(settings['device'], dtype=torch.bfloat16, enabled=settings['amp']):
        loss, metrics = partial_objective(model.parser, pilot_batch(row, settings['device']), row['example'].graph,
            model.vocabulary, prior, chunk_rows or settings['chunk_rows'], checkpoint_rows,
            settings.get('matching_cost', 'legacy'), settings.get('box_loss_mode', 'legacy'), settings.get('box_loss_weight', 1.))
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite streamed pretraining loss')
    if optimizer is not None:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parser.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return metrics


def summarize(metrics: list[dict]) -> dict:
    return {k: sum(r[k] for r in metrics) / len(metrics) for k in metrics[0]}


@torch.inference_mode()
def evaluate_pilot(model, prior, dataset, settings) -> dict:
    model.eval()
    metrics = [objective_step(model, prior, dataset[i], settings, checkpoint_rows=False) for i in range(len(dataset))]
    return summarize(metrics)


def ram_snapshot() -> dict:
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        name, value = line.split(':', 1)
        if name in {'MemAvailable', 'SwapTotal', 'SwapFree'}:
            values[name] = int(value.strip().split()[0]) * 1024
    return {'available_ram_gib': values['MemAvailable'] / 2**30,
        'swap_used_gib': (values['SwapTotal'] - values['SwapFree']) / 2**30}


def checkpoint_pilot(path: Path, model, optimizer, settings: dict, epoch: int, step: int, best: float,
                     dataset: FeatureDataset, signature: str):
    configuration = AutoencoderTrainConfig(model=model.config, decoder_epochs=0, parser_epochs=settings['epochs'], joint_epochs=0,
        batch_size=1, input_kind=settings.get('input_kind', 'pooled'), train_path=str(Path(settings['output_dir']) / 'train.jsonl'),
        val_path=str(Path(settings['output_dir']) / 'val.jsonl'), vocabulary_path=str(Path(settings['data_dir']) / 'vocabulary.json'))
    targets = torch.stack([dataset[i]['target'] for i in range(len(dataset))])
    mean = targets.mean(0)
    variance = (targets - mean).square().mean()
    model.anchor_parser()
    save_autoencoder(path, model, configuration, optimizer, epoch, step, best, mean, variance,
        signature, dataset.identity, dataset.signature)


def plot_pilot(output: Path) -> Path:
    records = [json.loads(line) for line in (output / 'epochs.jsonl').open()]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    epochs = [r['epoch'] for r in records]
    axes[0, 0].plot(epochs, [r['train']['loss'] for r in records], label='train')
    axes[0, 0].plot(epochs, [r['validation']['loss'] for r in records], label='validation')
    axes[0, 0].set_title('Supervision + explicit prior')
    axes[0, 0].legend()
    for name in ['attribute_mean_probability', 'relation_mean_probability']:
        axes[0, 1].plot(epochs, [r['validation'][name] for r in records], label=name.split('_')[0])
    axes[0, 1].set_yscale('log')
    axes[0, 1].set_title('Validation label probabilities')
    axes[0, 1].legend()
    axes[1, 0].plot(epochs, [r['validation']['hard_nodes'] for r in records], label='predicted nodes')
    axes[1, 0].plot(epochs, [r['validation']['annotated_nodes'] for r in records], label='annotated lower bound')
    axes[1, 0].set_title('Cardinality diagnostic')
    axes[1, 0].legend()
    for name in ['annotated_attribute_recall', 'annotated_edge_recall']:
        axes[1, 1].plot(epochs, [r['validation'][name] for r in records], label=name.split('_')[1])
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_title('Recall on annotated positives; not precision')
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.2)
    fig.tight_layout()
    path = output / 'metrics.png'
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def run_pilot(settings: dict):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(settings.get('deterministic', True))
    output = Path(settings['output_dir'])
    prepare_pilot(settings)
    train = FeatureDataset(output / 'train.jsonl', settings.get('input_kind', 'pooled'))
    val = FeatureDataset(output / 'val.jsonl', settings.get('input_kind', 'pooled'))
    if train.signature != val.signature:
        raise ValueError('Pilot features use inconsistent backbones')
    if {e.source_group for e in train.examples} & {e.source_group for e in val.examples}:
        raise ValueError('Pilot training/validation family leakage')
    vocabulary = Vocabulary.load(Path(settings['data_dir']) / 'vocabulary.json')
    for row in train.examples + val.examples:
        validate_image_graph(row.graph, vocabulary, settings['model']['max_nodes'])
    if not settings['allow_training']:
        raise RuntimeError('Pilot training requires explicit authorization')
    signature_settings = {k: v for k, v in settings.items() if k not in {'resume', 'max_epochs_this_run', 'telegram', 'notify_seconds'}}
    signature_data = {'settings': signature_settings, 'train': image_sha256(output / 'train.jsonl'),
        'val': image_sha256(output / 'val.jsonl'), 'vocabulary': vocabulary.fingerprint(),
        'code': {n: image_sha256(Path(__file__).parent / n) for n in ['pretraining_pilot.py', 'partial_pretraining.py', 'parser.py', 'matching.py',
            'spatial_queries.py', 'symbolic_matching.py', 'config.py', 'graph_encoder.py', 'discrete.py', 'autoencoder.py', 'schema.py']}}
    initialization = settings.get('initialize_from_checkpoint')
    if initialization:
        if settings.get('resume'):
            raise ValueError('Choose either checkpoint initialization or epoch-boundary resume')
        signature_data['initial_checkpoint_sha256'] = image_sha256(Path(initialization))
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    model, prior = make_pilot_model(settings, train, vocabulary)
    if initialization:
        initialize_curriculum_stage(model, initialization, train.identity)
    validation_interval = settings.get('validation_interval_epochs', 1)
    if not isinstance(validation_interval, int) or validation_interval < 1:
        raise ValueError('Validation interval must be a positive number of epochs')
    optimizer = torch.optim.AdamW(model.parser.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'],
        fused=settings['device'] == 'cuda')
    start_epoch, step, best = 0, 0, math.inf
    checkpoint_path = output / 'last.pt'
    if settings.get('resume'):
        model, payload = load_autoencoder(checkpoint_path, settings['device'])
        if payload['training_signature'] != signature:
            raise ValueError('Incompatible pilot resume: architecture, objective, code, data or ontology changed')
        optimizer = torch.optim.AdamW(model.parser.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'],
            fused=settings['device'] == 'cuda')
        optimizer.load_state_dict(payload['optimizer'])
        restore_rng(payload)
        start_epoch, step, best = payload['epoch'], payload['step'], payload['best_fve']
    elif checkpoint_path.exists():
        raise FileExistsError('Pilot checkpoint exists; resume explicitly or use a new output directory')
    atomic_json(output / 'config.json', settings)
    atomic_json(output / 'identity.json', signature_data)
    notifications = PilotNotifications(output, settings['telegram'])
    start_time = time.monotonic()
    last_notice = start_time
    total_steps = settings['epochs'] * len(train)
    durations = []
    validation_seconds = 0.
    state = {'status': 'running', 'phase': 'partial_parser_pretraining', 'epoch': start_epoch, 'step': step, 'total_steps': total_steps}
    atomic_json(output / 'state.json', state)
    notifications.send(f"GraphBind small pretraining pilot started. {len(train)} train / {len(val)} validation records; full graphs up to {settings['model']['max_nodes']} slots. BF16, streamed {settings['chunk_rows']}-row relations. Prior mode: {prior.mode}. ETA follows measured steps. No annotation API calls.")
    try:
        began = time.monotonic()
        initial = evaluate_pilot(model, prior, val, settings)
        validation_seconds = time.monotonic() - began
        atomic_json(output / f'validation_before_epoch_{start_epoch}.json', initial)
        end_epoch = min(settings['epochs'], start_epoch + settings.get('max_epochs_this_run', settings['epochs']))
        for epoch in range(start_epoch, end_epoch):
            model.train()
            order = list(range(len(train)))
            random.Random(settings['seed'] + epoch).shuffle(order)
            metrics = []
            for index in order:
                torch.cuda.synchronize() if settings['device'] == 'cuda' else None
                began = time.monotonic()
                row = objective_step(model, prior, train[index], settings, optimizer)
                torch.cuda.synchronize() if settings['device'] == 'cuda' else None
                seconds = time.monotonic() - began
                durations.append(seconds)
                metrics.append(row)
                step += 1
                rate_seconds = sum(durations[-32:]) / min(32, len(durations))
                remaining_validations = sum((e + 1) % validation_interval == 0 or e + 1 == settings['epochs'] for e in range(epoch, settings['epochs']))
                eta = (total_steps - step) * rate_seconds + remaining_validations * validation_seconds
                state.update(epoch=epoch, step=step, eta_seconds=eta, eta_scope='training steps plus measured validation; excludes future plotting/checkpoint overhead',
                    elapsed_seconds=time.monotonic() - start_time, metrics=row, step_seconds=seconds,
                    peak_cuda_allocated_gib=torch.cuda.max_memory_allocated() / 2**30 if settings['device'] == 'cuda' else 0.,
                    updated_at=time.time(), **ram_snapshot())
                if state['available_ram_gib'] < settings['minimum_available_ram_gib'] or state['swap_used_gib'] > settings['maximum_swap_used_gib']:
                    raise RuntimeError('Memory headroom/swap limit reached; stopped instead of truncating graphs')
                atomic_json(output / 'state.json', state)
                with (output / 'steps.jsonl').open('a') as handle:
                    handle.write(json.dumps(state) + '\n')
                if step % 12 == 0:
                    print(json.dumps(state), flush=True)
                if time.monotonic() - last_notice >= settings['notify_seconds']:
                    notifications.send(f"GraphBind pilot: epoch {epoch + 1}/{settings['epochs']}, step {step}/{total_steps}. Loss {row['loss']:.3f}; prior {row['prior_penalty']:.3f}; predicted nodes {row['hard_nodes']:.0f}; positive-edge recall {row['annotated_edge_recall']:.3f} (not precision). {1 / rate_seconds:.2f} records/s; peak CUDA {state['peak_cuda_allocated_gib']:.2f} GiB; ETA ~{eta / 60:.1f} min.")
                    last_notice = time.monotonic()
            if (epoch + 1) % validation_interval and epoch + 1 != end_epoch:
                continue
            began = time.monotonic()
            validation = evaluate_pilot(model, prior, val, settings)
            validation_seconds = time.monotonic() - began
            criterion = validation['loss']
            improved = criterion < best
            best = min(best, criterion)
            checkpoint_pilot(checkpoint_path, model, optimizer, settings, epoch + 1, step, best, train, signature)
            if improved:
                checkpoint_pilot(output / 'best.pt', model, optimizer, settings, epoch + 1, step, best, train, signature)
            record = {'epoch': epoch + 1, 'step': step, 'train': summarize(metrics), 'validation': validation,
                'validation_seconds': validation_seconds, 'checkpoint_criterion': 'partial supervised loss plus explicit prior; not semantic accuracy'}
            with (output / 'epochs.jsonl').open('a') as handle:
                handle.write(json.dumps(record) + '\n')
            notifications.send(f"GraphBind pilot epoch {epoch + 1} complete. Val loss {criterion:.3f}; val attribute mean p {validation['attribute_mean_probability']:.5f}; relation mean p {validation['relation_mean_probability']:.7f}; predicted nodes {validation['hard_nodes']:.1f}; annotated edge recall {validation['annotated_edge_recall']:.3f}. Checkpoint saved. No graph truncation.")
            notifications.send('GraphBind pilot learning and saturation diagnostics. Positive recall alone does not establish graph fidelity.', photo=plot_pilot(output))
        state.update(status='completed' if end_epoch == settings['epochs'] else 'checkpointed', epoch=end_epoch, step=step,
            updated_at=time.time(), elapsed_seconds=time.monotonic() - start_time, eta_seconds=0. if end_epoch == settings['epochs'] else state.get('eta_seconds'))
        atomic_json(output / 'state.json', state)
        notifications.send(f"GraphBind pilot {state['status']}: {step} steps. Checkpoints and graph-density metrics saved. This is parser initialization, not validated autoencoder reconstruction; no scaling launched.")
    except BaseException as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error), updated_at=time.time())
        atomic_json(output / 'state.json', state)
        notifications.send(f"GraphBind pilot stopped at step {step}: {type(error).__name__}. Existing checkpoints retained; no automatic corpus scaling.")
        raise
    finally:
        notifications.close()
    return model

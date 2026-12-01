from pathlib import Path
import hashlib
import json
import math
import shutil
import torch
from .image_data import atomic_json


def continued_budget(previous: dict, limits: dict[str, int]) -> dict:
    original = previous['limits']
    used = previous['used_seconds']
    if set(limits) != set(original) or set(used) != set(original):
        raise ValueError('Continuation must retain every original accounting phase')
    if any(not isinstance(value, int) or value <= 0 for value in limits.values()):
        raise ValueError('Continuation phase limits must be positive integer seconds')
    maximum = sum(original.values())
    if sum(limits.values()) != maximum or previous['maximum_total_seconds'] != maximum:
        raise ValueError('Continuation cannot change the original total GPU budget')
    if any(not math.isfinite(value) or value < 0 or value > limits[name] for name, value in used.items()):
        raise ValueError('Continuation must charge all spent time within the revised phase limits')
    return {'limits': dict(limits), 'used_seconds': dict(used), 'active_phase': None,
        'maximum_total_seconds': maximum, 'scope': previous['scope']}


def prepare_continuation(source: Path, settings: dict) -> dict:
    output = Path(settings['output_dir'])
    if output.exists():
        raise FileExistsError(f'Continuation destination already exists: {output}')
    previous = json.loads((source/'run_identity.json').read_text())['settings']
    allowed = {'output_dir', 'budget_seconds'}
    if set(previous) != set(settings) or any(previous[key] != settings[key] for key in previous if key not in allowed):
        raise ValueError('This continuation may only change output location and the explicit budget allocation')
    budget = continued_budget(json.loads((source/'budget.json').read_text()), settings['budget_seconds'])
    required = {'pooled_graph', 'spatial_graph', 'pooled_bag', 'spatial_bag', 'pooled_parser'}
    completed = {p.name.removesuffix('_completed.json') for p in (source/'warmstarts').glob('*_completed.json')}
    if completed != required or (source/'cycle_result.json').exists():
        raise ValueError('Expected exactly five completed warmstarts and an interrupted spatial parser')
    names = ['selection.json', 'vocabulary.json', 'cache_state.json', 'cache_budget_charged.json',
        'diagnostic_budget_charged.json', 'native_budget_charged.json', 'diagnostic_runtime.json',
        'native_preflight.json', 'native_stochastic_resume.json', 'native_capacity.json',
        'workload_benchmark.json', 'feature_information_diagnostic.json', 'batch_readiness_audit.json',
        'memory_baseline.json']
    optional = ['environment.json', 'initialization_preview_invalidated.json']
    names.extend(name for name in optional if (source/name).exists())
    for component in sorted(required):
        result = json.loads((source/'warmstarts'/f'{component}_completed.json').read_text())
        if result['component'] != component or result['selected_epoch'] != 1:
            raise ValueError(f'Expected a completed selected first epoch for {component}')
        names.extend(f'warmstarts/{component}_{suffix}' for suffix in ['completed.json', 'best.pt', 'last.pt'])
    for name in names:
        if not (source/name).is_file():
            raise FileNotFoundError(source/name)
    caches = ['native_features', 'pixels', 'controlled']
    if any(not (source/name).is_dir() for name in caches):
        raise ValueError('Frozen cache directories are missing')
    if (source/'warmstarts/spatial_parser_last.pt').exists():
        raise ValueError('Unexpected spatial parser last checkpoint; audit before choosing initialization')
    output.mkdir(parents=True)
    artifacts = {}
    for name in names:
        path = source/name
        artifacts[name] = {'source': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        destination = output/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith('.pt'):
            destination.symlink_to(path.resolve())
        else:
            shutil.copyfile(path, destination)
    for name in caches:
        (output/name).symlink_to((source/name).resolve(), target_is_directory=True)
    atomic_json(output/'budget.json', budget)
    manifest = {'source_run': str(source.resolve()), 'same_exact_cohort': True,
        'original_budget': json.loads((source/'budget.json').read_text()), 'continued_budget': budget,
        'completed_components_reused': sorted(required), 'partial_optimizer_state_reused': False,
        'spatial_parser_initialization': 'Original pretrained decoder plus original fresh parser adapter; repeat the complete same-source epoch.',
        'scope': 'No architecture, feature, split, vocabulary, graph inventory, objective or data-budget changes. Joint-stage allowance includes before/after development predictions. No paid requests or Batch-worker changes.',
        'artifacts': artifacts}
    atomic_json(output/'continuation.json', manifest)
    return manifest


def migrate_supervised_grammar_contract(path: Path) -> dict:
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    payload = torch.load(path, weights_only=True, map_location='cpu')
    stage = payload['stage']
    allowed = {'pooled_graph', 'spatial_graph', 'pooled_bag', 'spatial_bag', 'pooled_parser'}
    if stage.get('component') not in allowed or stage.get('epoch') != 1:
        raise ValueError('Grammar migration is restricted to completed supervised epoch checkpoints; no joint state migration')
    key = 'grammar_token_enforcer_policy'
    if key in payload:
        raise ValueError('Checkpoint already declares a token-enforcer policy; audit before migration')
    if payload.get('grammar_array_guard') != 2_147_483_647:
        raise ValueError('Unexpected source grammar contract')
    policy = 'tokenizer_alphabet_preserved_array_override_v2'
    payload[key] = policy
    note = {'source_checkpoint_sha256': source_hash, 'new_policy': policy,
        'tensor_optimizer_rng_changes': False,
        'scope': 'Completed SFT uses unrestricted teacher-forced likelihood, not grammar sampling. All stored tensors, optimizers and RNG are unchanged. Old grammar-constrained predictions are invalidated; no joint checkpoint is migrated.'}
    payload['checkpoint_contract_migration'] = note
    temporary = path.with_suffix('.migration.pt')
    torch.save(payload, temporary)
    temporary.replace(path)
    return note

from pathlib import Path
import hashlib
import json
import os
import time
import torch
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.pretraining_pilot import PilotNotifications
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder, load_reset_checkpoint
from graphbind.relational_data import reset_vocabulary
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.relational_generation_audit import decode_consistency_metrics
from graphbind.relational_training import CycleBudget, memory_guard
from graphbind.schema import SceneGraph


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/relational_reset.json'
DESTINATION = Path('/home/boni/projects/graphbind/runs/relational_incremental_decode_20261106_v28')
FORCED_TOKENS = 128


@torch.no_grad()
def check(settings: dict) -> dict:
    if DESTINATION.exists():
        raise FileExistsError('Retain the earlier decode diagnostic; choose another explicit destination')
    DESTINATION.mkdir(parents=True);source = Path(settings['output_dir'])
    budget = CycleBudget(source, settings['budget_seconds']);budget.activate('evaluation')
    notifier = PilotNotifications(DESTINATION, settings['telegram']);started = time.monotonic()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
    guard = {**settings, 'output_dir': str(DESTINATION)}
    try:
        memory_guard(guard)
        checkpoint = source/'supervised_initialization.pt'
        atomic_json(DESTINATION/'provenance.json', {'checkpoint': str(checkpoint),
            'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'snapshot_root': str(ROOT), 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'forced_tokens': FORCED_TOKENS, 'no_weight_updates': True, 'final_families_opened': False})
        controller = LatentGraphLM(settings['model_id'], settings['revision'], local_model_path=settings['local_model_path'], max_pixels=384**2)
        model = RelationalFeatureAutoencoder(controller, reset_vocabulary(settings), NativeFeatureContract(), settings['adapter_rank'], settings['context_limit'])
        load_reset_checkpoint(checkpoint, model, restore_rng=False);model.eval()
        selection = json.loads((source/'selection.json').read_text())
        rows = [next(row for row in selection['splits']['dev'] if row['id']==key) for key in ['gqa:2399095','psg:2330898']]
        results = [];tokenizer = controller.processor.tokenizer
        for arm in ['pooled','spatial']:
            for row in rows:
                features = feature_for(row, source, model.contract);latents = features.parser_latents(arm)
                text = canonical_graph_json(SceneGraph.model_validate(row['graph']))
                ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False)[:FORCED_TOKENS])
                prefix_length = latents.tensors['input_ids'].shape[-1]
                def force(batch_id: int, inputs: torch.Tensor) -> list[int]:
                    return [int(ids[inputs.shape[-1]-prefix_length])]
                inputs = {key: value.to(controller.device) for key, value in latents.tensors.items()}
                with model.adapter(f'{arm}_parser'):
                    hidden = model._teacher_hidden(features, arm, ids)
                    expected = model.base.lm_head(hidden).float()
                    with controller.cached_vision(latents):
                        output = model.base.generate(**inputs, pixel_values=torch.zeros(1,device=controller.device),
                            do_sample=False, max_new_tokens=len(ids), use_cache=True, prefix_allowed_tokens_fn=force,
                            return_dict_in_generate=True, output_logits=True)
                    generated = output.sequences[0, prefix_length:].cpu()
                    if not torch.equal(generated, ids):
                        raise ValueError('Forced teacher prefix differs; do not compare unmatched cached/full trajectories')
                    cached = torch.cat(output.logits,0).float()
                    value = {'arm': arm, 'id': row['id'], 'forced_teacher_prefix_identical': True,
                        **decode_consistency_metrics(expected,cached)}
                    results.append(value);atomic_json(DESTINATION/'partial_results.json',{'records':results})
                budget.tick();memory_guard(guard)
        result = {'status': 'completed_diagnostic', 'seconds': time.monotonic()-started, 'records': results,
            'scope': 'Same forced development prefix, full-sequence no-cache teacher forward versus actual128-step cached generate. BF16 kernel/shape differences are measured, not claimed bit-exact. This is not a generated graph or graph-fidelity result.',
            'new_training_updates':0,'final_families_opened':False}
        atomic_json(DESTINATION/'result.json',result)
        notifier.send(f'GraphBind incremental decode check:4 matched128-token trajectories measured. Minimum top1 agreement {min(v["top1_agreement"] for v in results):.3f}; largest mean KL {max(v["mean_distribution_kl_nats"] for v in results):.5f} nats/token. No training or final-family access.')
        return result
    finally:
        budget.tick(enforce=False);notifier.close()


if __name__=='__main__':
    print(json.dumps(check(json.loads(CONFIG.read_text())),indent=2))

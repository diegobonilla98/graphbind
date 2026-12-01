from pathlib import Path
import gc
import hashlib
import html
import json
import os
import time
import torch
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import GraphSampleError, LatentGraphLM, VisualLatents
from graphbind.json_grammar import JSONGrammar
from graphbind.latent_graph_reporting import render_semantic_graphs
from graphbind.pretraining_pilot import PilotNotifications
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder, load_reset_checkpoint
from graphbind.relational_data import reset_vocabulary
from graphbind.relational_evaluation import actual_predictions, feature_for
from graphbind.relational_features import NativeFeatureContract, NativeFeatureRecord
from graphbind.relational_generation_audit import label_predicate_mask, loss_partition
from graphbind.relational_training import CycleBudget, memory_guard
from graphbind.schema import SceneGraph


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/relational_reset.json'
DESTINATION = Path('/home/boni/projects/graphbind/runs/relational_generation_audit_20261106_v27')
DIAGNOSTIC_GENERATION_TOKENS = 1024
MAXIMUM_AUDIT_SECONDS = 2400


def input_suffix(latents: VisualLatents, tokens: torch.Tensor, device: torch.device) -> dict:
    inputs = {key: value.to(device).clone() for key, value in latents.tensors.items()}
    suffix = tokens.to(device)[None]
    inputs['input_ids'] = torch.cat([inputs['input_ids'], suffix], -1)
    inputs['attention_mask'] = torch.cat([inputs['attention_mask'], torch.ones_like(suffix)], -1)
    if 'mm_token_type_ids' in inputs:
        inputs['mm_token_type_ids'] = torch.cat([inputs['mm_token_type_ids'], torch.zeros_like(suffix)], -1)
    return inputs


@torch.no_grad()
def likelihood_probe(model: RelationalFeatureAutoencoder, row: dict, features: NativeFeatureRecord,
                     wrong: NativeFeatureRecord, arm: str) -> dict:
    tokenizer = model.controller.processor.tokenizer
    text = canonical_graph_json(SceneGraph.model_validate(row['graph']))
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    eos = model.base.generation_config.eos_token_id
    eos = eos if isinstance(eos, int) else eos[0]
    tokens = torch.tensor(encoded['input_ids']+[eos])
    mask = torch.cat([label_predicate_mask(text, encoded['offset_mapping']), torch.tensor([False])])
    zero_latents = features.latents.controlled('zero')
    zero = NativeFeatureRecord(torch.zeros_like(features.levels), zero_latents, features.image_sha256, features.contract_checksum)
    result = {'id': row['id'], 'arm': arm, 'teacher_text': text, 'conditions': {}}
    for name, record, bank in [('correct', features, f'{arm}_parser'), ('wrong_image', wrong, f'{arm}_parser'),
                               ('zero', zero, f'{arm}_parser'), ('pretrained_correct', features, None)]:
        with model.adapter(bank):
            hidden = model._teacher_hidden(record, arm, tokens)
            probabilities = []
            for start in range(0, len(tokens), 32):
                logits = model.base.lm_head(hidden[start:start+32]).float()
                target = tokens[start:start+32].to(logits.device)
                probabilities.append(logits.log_softmax(-1).gather(-1, target[:, None])[:, 0].cpu())
            result['conditions'][name] = loss_partition(torch.cat(probabilities), mask)
            if name == 'correct':
                latents = record.parser_latents(arm)
                allowed = model.controller.grammar
                if allowed is None:
                    model.controller.grammar = JSONGrammar(tokenizer, [eos])
                prefix_function = model.controller.grammar.prefix_function(model.schema)
                prefix = latents.tensors['input_ids'][0].tolist()
                forbidden = []
                for offset, token in enumerate(tokens.tolist()):
                    if token not in prefix_function(0, torch.tensor(prefix)):
                        forbidden.append({'offset': offset, 'token': token})
                        break
                    prefix.append(token)
                result['teacher_grammar_incompatibilities'] = forbidden
                comparisons = []
                for offset in sorted({0, min(24, len(tokens)-1), len(tokens)-1}):
                    expected = model.base.lm_head(hidden[offset:offset+1]).float()[0]
                    inputs = input_suffix(latents, tokens[:offset], model.controller.device)
                    with model.controller.cached_vision(latents):
                        actual = model.base.generate(**inputs, pixel_values=torch.zeros(1, device=model.controller.device),
                            do_sample=False, max_new_tokens=1, use_cache=True,
                            return_dict_in_generate=True, output_logits=True).logits[0].float()[0]
                    comparisons.append({'teacher_offset': offset, 'max_abs_logit_difference': float((expected-actual).abs().max()),
                        'teacher_top1': tokenizer.decode([int(expected.argmax())]),
                        'generation_top1': tokenizer.decode([int(actual.argmax())]),
                        'top1_same': bool(expected.argmax()==actual.argmax())})
                result['teacher_generation_comparison'] = comparisons
    return result


def audit(settings: dict) -> dict:
    source = Path(settings['output_dir'])
    if DESTINATION.exists():
        raise FileExistsError('Retain the previous audit; choose a new explicit destination')
    DESTINATION.mkdir(parents=True)
    atomic_json(DESTINATION/'settings.json', {'source_settings': settings, 'diagnostic_generation_tokens': DIAGNOSTIC_GENERATION_TOKENS,
        'maximum_seconds': MAXIMUM_AUDIT_SECONDS, 'no_weight_updates': True, 'final_families_opened': False,
        'scope': 'Development-only bounded diagnostic. Shorter generation budget does not alter the production30720-token recipe. Unfinished graphs are failures, never truncated accepted outputs.'})
    checkpoint = source/'supervised_initialization.pt'
    atomic_json(DESTINATION/'provenance.json', {'checkpoint': str(checkpoint.resolve()),
        'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'snapshot_root': str(ROOT),
        'probe_helper_sha256': hashlib.sha256((ROOT/'graphbind/relational_generation_audit.py').read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
    budget = CycleBudget(source, settings['budget_seconds']);budget.activate('evaluation')
    notifier = PilotNotifications(DESTINATION, settings['telegram'])
    started = time.monotonic();controller = None
    memory_settings = {**settings, 'output_dir': str(DESTINATION)}
    def progress(value: dict) -> None:
        budget.tick();memory_guard(memory_settings)
        atomic_json(DESTINATION/'generation_progress.json', value)
        if time.monotonic()-started > MAXIMUM_AUDIT_SECONDS:
            raise RuntimeError('Bounded development diagnostic exceeded2400seconds; no training or partial-graph acceptance')
    try:
        memory_guard(memory_settings)
        controller = LatentGraphLM(settings['model_id'], settings['revision'], local_model_path=settings['local_model_path'], max_pixels=384**2)
        controller.progress_callback = progress
        model = RelationalFeatureAutoencoder(controller, reset_vocabulary(settings), NativeFeatureContract(), settings['adapter_rank'], settings['context_limit'])
        load_reset_checkpoint(checkpoint, model, restore_rng=False);model.eval()
        selection = json.loads((source/'selection.json').read_text())
        wanted = ['gqa:2399095', 'psg:2330898', 'psg:2343935', 'gqa:2416315']
        rows = [next(row for row in selection['splits']['dev'] if row['id']==name) for name in wanted]
        records = [feature_for(row, source, model.contract) for row in rows]
        notifier.send('GraphBind: all6 warmstarts completed, but development generation exhausted joint-stage time before any RL update. Running a bounded development-only parser audit, charging the remaining original evaluation budget. No new training, final-family access or annotation requests.')
        probes = []
        for arm in ['pooled', 'spatial']:
            for index, row in enumerate(rows):
                probes.append(likelihood_probe(model, row, records[index], records[(index+1)%len(records)], arm))
                atomic_json(DESTINATION/'likelihood_probes.json', {'records': probes});budget.tick()
        summaries = {}
        for arm in ['spatial', 'pooled']:
            def update(count: int, total: int) -> None:
                atomic_json(DESTINATION/'state.json', {'stage': 'diagnostic_generation', 'arm': arm, 'completed': count, 'total': total})
                notifier.send(f'GraphBind bounded audit {arm}: {count}/{total} development records; no optimizer updates.')
            summary = actual_predictions(model, rows, source, arm, DESTINATION/arm, DIAGNOSTIC_GENERATION_TOKENS, update)
            summaries[arm] = summary
            valid = [value for value in summary['records'] if value['status']=='valid_complete_graph']
            if valid:
                picture = DESTINATION/f'{arm}_examples.png'
                render_semantic_graphs(valid, picture, f'Bounded diagnostic: actual {arm} graphs', 'Development only;1024-token diagnostic. Complete graphs only; unfinished outputs retained separately.')
                notifier.send(f'GraphBind actual {arm} diagnostic: {summary["valid"]}/{summary["total"]} complete graphs. Supplied-positive edge coverage {summary["positive_edge_coverage"]:.4f}; no natural precision claim.', photo=picture)
        raw = []
        for arm in ['pooled', 'spatial']:
            with model.adapter(f'{arm}_parser'):
                try:
                    text, tokens = controller.generate_text(records[0].parser_latents(arm), token_budget=512, chunk_tokens=512)
                    value = {'arm': arm, 'text': text, 'tokens': len(tokens), 'status': 'terminated_unconstrained_text'}
                except GraphSampleError as error:
                    value = {'arm': arm, 'status': 'unfinished_unconstrained_text', 'error': str(error), 'text': controller.last_generation.get('text')}
            raw.append(value);atomic_json(DESTINATION/'unconstrained_generation.json', {'records': raw});budget.tick()
        cards = []
        for arm, summary in summaries.items():
            for record in summary['records']:
                prediction = record.get('prediction')
                body = json.dumps(prediction, indent=2) if prediction else record.get('raw_text', '')
                picture = next(row for row in rows if row['id']==record['id'])
                image_path = source/'pixels'/Path(picture['image_path']).name
                cards.append(f'<article><h2>{html.escape(arm+" / "+record["id"])}</h2><p>{html.escape(record["status"])}</p><img src="{image_path.resolve().as_uri()}"><pre>{html.escape(body)}</pre></article>')
        (DESTINATION/'prediction_review.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1100px;margin:auto}img{max-width:600px}pre{white-space:pre-wrap}article{border-top:1px solid #ccc;padding:20px}</style><h1>Development-only diagnostic: complete graphs and unfinished failures</h1>'+''.join(cards))
        result = {'status': 'completed_diagnostic', 'seconds': time.monotonic()-started, 'summaries': summaries,
            'likelihood_probes': probes, 'new_training_updates': 0, 'final_families_opened': False,
            'production_token_budget_unchanged': settings['generation_token_budget']}
        atomic_json(DESTINATION/'result.json', result);atomic_json(DESTINATION/'state.json', {'stage': 'completed_diagnostic'})
        notifier.send(f'GraphBind bounded development audit complete in{result["seconds"]/60:.1f}min. Both arms, correct/wrong/zero likelihoods and actual raw graphs retained. No joint training or final-family evaluation has occurred.')
        return result
    except BaseException as error:
        retained = controller.last_generation if controller is not None else {}
        atomic_json(DESTINATION/'failure.json', {'error_type': type(error).__name__, 'error': str(error), 'raw_text': retained.get('text')})
        notifier.send(f'GraphBind bounded audit stopped: {type(error).__name__}: {error}. Retained outputs remain development diagnostics.')
        raise
    finally:
        budget.tick(enforce=False);notifier.close();gc.collect()


if __name__ == '__main__':
    print(json.dumps({key: value for key, value in audit(json.loads(CONFIG.read_text())).items() if key not in {'summaries', 'likelihood_probes'}}, indent=2))

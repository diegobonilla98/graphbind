from pathlib import Path
import hashlib
import json
import time
import torch
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import GraphContextFeatures, GraphContextReadout, LatentGraphLM, VisualLatents, registered_coco_pixels
from graphbind.latent_graph_reporting import render_semantic_graphs
from graphbind.pretraining_pilot import PilotNotifications
from graphbind.schema import SceneGraph
from graphbind.symbolic_audit import symbolic_alignment

CONFIG = Path(__file__).resolve().parents[1] / 'configs/latent_graph_lm_pilot.json'
FRESH_IMAGES_PER_SOURCE = 4


@torch.inference_mode()
def evaluate(settings: dict) -> dict:
    output = Path(settings['output_dir'])
    evaluation = output / 'coarse_evaluation'
    evaluation.mkdir(exist_ok=True)
    torch.set_num_threads(settings['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    selection = json.loads((Path(settings['source_run']) / 'selection.json').read_text())['splits']
    reviewed = {selection['val'][i]['example']['id'] for i in [0, 64, 128]}
    chosen = []
    for source in ['gqa', 'paco', 'psg']:
        pool = [r for r in selection['val'] if r['example']['provenance']['dataset'] == source and r['example']['id'] not in reviewed]
        pool.sort(key=lambda r: hashlib.sha256(f"{settings['seed']}:coarse:{r['example']['id']}".encode()).hexdigest())
        chosen.extend(pool[:FRESH_IMAGES_PER_SOURCE])
    selection_proof = {'ids': [r['example']['id'] for r in chosen],
        'families': [r['example']['source_group'] for r in chosen], 'excluded_prompt_development_ids': sorted(reviewed),
        'scope': 'Fixed hash-random selection before new-model outputs; same global validation families, no refitting. Pretrained foundation may have seen these public images.'}
    selection_path = evaluation / 'selection.json'
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection_proof:
        raise ValueError('Coarse evaluation selection differs from frozen IDs')
    atomic_json(selection_path, selection_proof)
    checkpoint = torch.load(output / 'decoder_objects.pt', weights_only=True, map_location='cpu')
    model = LatentGraphLM(settings['model_id'], settings['revision'], max_pixels=settings['max_pixels'],
        local_model_path=settings.get('local_model_path'))
    if checkpoint['vocabulary_checksum'] != model.vocabulary_checksum:
        raise ValueError('Pretrained symbol vocabulary differs from graph decoder checkpoint')
    decoder = GraphContextReadout(checkpoint['feature_dim'], checkpoint['target_dim']).cuda()
    decoder.load_state_dict(checkpoint['decoder_state'])
    decoder.eval()
    encoder = GraphContextFeatures(model, evaluation / 'graph_only_features.pt')
    mean = checkpoint['target_train_mean'].cuda()
    latents_by_id = {}
    pixels = {}
    for record in chosen:
        example = record['example']
        name = example['id'].replace(':', '_')
        pixels[name] = registered_coco_pixels(example['image_path'], record['image_sha256'], evaluation / 'pixels')
        cache = evaluation / 'vision' / f'{name}.pt'
        if cache.exists():
            latents = VisualLatents.load(cache)
        else:
            latents = model.encode_image(pixels[name]);latents.save(cache)
        latents_by_id[example['id']] = latents
    original_vision = model.model.model.visual.forward
    def forbidden_pixel_backend(*args, **kwargs):
        raise AssertionError('Real pixel vision backend was invoked after the native latent cache boundary')
    model.model.model.visual.forward = forbidden_pixel_backend
    notifier = PilotNotifications(evaluation, settings['telegram'])
    records, embeddings, targets = [], {}, {}
    started = time.monotonic()
    try:
        for index, source in enumerate(chosen):
            example = source['example'];name = example['id'].replace(':', '_')
            target_record = torch.load(source['feature_path'], weights_only=True)
            if target_record['image_sha256'] != source['image_sha256']:
                raise ValueError('Native input image and fixed SigLIP target refer to different original bytes')
            target = torch.nn.functional.normalize(target_record['pooled'].float(), dim=0).cuda()
            targets[example['id']] = target
            artifact = evaluation / f'{name}.json'
            if artifact.exists():
                record = json.loads(artifact.read_text())
                graph = SceneGraph.model_validate(record['prediction'])
            else:
                model.progress_callback = lambda state: atomic_json(evaluation / 'generation_progress.json', {'id': example['id'], **state})
                graph, text, tokens = model.generate_inventory(latents_by_id[example['id']],
                    chunk_tokens=settings['generation_chunk_tokens'], token_budget=settings['generation_token_budget'])
                record = {'id': example['id'], 'source': example['provenance']['dataset'], 'image_path': str(pixels[name]),
                    'prediction': graph.model_dump(), 'raw_text': text, 'generated_tokens': len(tokens),
                    'revision': model.revision, 'cached_vision_calls': model.last_vision_cache_calls,
                    'scope': 'Explicit object/attribute/multiplicity bottleneck: no relational edges or cross-fact identity.'}
            embedding = decoder(graph, encoder, 'objects')
            embeddings[example['id']] = embedding
            error = float((embedding - target).square().sum())
            baseline = float((mean - target).square().sum())
            record.update(reconstruction_squared_error=error, baseline_squared_error=baseline,
                individual_fve=1 - error / baseline,
                symbolic_audit=symbolic_alignment(graph, SceneGraph.model_validate(example['graph'])))
            atomic_json(artifact, record)
            records.append(record)
            elapsed = time.monotonic() - started
            state = {'stage': 'coarse_image_graph_embedding_evaluation', 'completed': index + 1, 'records': len(chosen),
                'eta_seconds': (len(chosen) - index - 1) * elapsed / (index + 1)}
            atomic_json(evaluation / 'state.json', state)
            notifier.send(f"GraphBind coarse strict autoencoder: {index+1}/{len(chosen)} fresh images; ETA {state['eta_seconds']/60:.1f} min. {record['id']}: {len(graph.nodes)} objects, per-image FVE {100*record['individual_fve']:.1f}%. This is a coarse semantic inventory, not a relational fidelity score.")
            print(json.dumps(state), flush=True)
        summary = {}
        for source in ['gqa', 'paco', 'psg']:
            selected = [r for r in records if r['source'] == source]
            wrong = selected[1:] + selected[:1]
            error = sum(r['reconstruction_squared_error'] for r in selected)
            baseline = sum(r['baseline_squared_error'] for r in selected)
            wrong_error = sum(float((embeddings[w['id']] - targets[r['id']]).square().sum()) for r, w in zip(selected, wrong))
            summary[source] = {'images': len(selected), 'actual_autoencoder_fve': 1 - error / baseline,
                'wrong_image_graph_fve': 1 - wrong_error / baseline,
                'mean_objects': sum(len(r['prediction']['nodes']) for r in selected) / len(selected)}
        total = sum(r['reconstruction_squared_error'] for r in records)
        baseline = sum(r['baseline_squared_error'] for r in records)
        result = {'sources': summary, 'actual_autoencoder_fve': 1 - total / baseline,
            'images': len(records), 'selection': selection_proof, 'real_pixel_backend_calls_during_parsing': 0,
            'parser_adaptation_steps': 0, 'decoder_training_records': 1020,
            'scope': 'Actual image -> cached pretrained native spatial visual embeddings -> discrete object/attribute graph -> trained graph-only SigLIP2 reconstruction. Frozen pretrained parser, source-trained decoder. No graph labels/boxes enter parsing. Coarse explicit ablation; no claims of relational fidelity or globally invertible image embeddings.'}
        atomic_json(evaluation / 'audit.json', result)
        atomic_json(evaluation / 'actual_predictions.json', {'records': records})
        torch.save({'predictions': {k:v.cpu() for k,v in embeddings.items()}, 'targets':{k:v.cpu() for k,v in targets.items()}}, evaluation / 'reconstructed_embeddings.pt')
        render_semantic_graphs([next(r for r in records if r['source']==source) for source in ['gqa','paco','psg']],
            evaluation / 'actual_semantic_bottleneck.png', 'Actual coarse image-embedding -> object/attribute graph -> image-embedding')
        atomic_json(evaluation / 'state.json', {'stage': 'completed', 'images': len(records), 'automatic_scaling': False})
        notifier.send(f"GraphBind coarse strict autoencoder completed {len(records)} fixed fresh images. Aggregate FVE {100*result['actual_autoencoder_fve']:.2f}%; per-source {json.dumps(summary)}. Complete graphs retained; this is NOT a full relational-graph solution.", photo=evaluation / 'actual_semantic_bottleneck.png')
        return result
    finally:
        model.model.model.visual.forward = original_vision
        notifier.close()
        encoder.save()


if __name__ == '__main__':
    evaluate(json.loads(CONFIG.read_text()))

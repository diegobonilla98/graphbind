from pathlib import Path
import json
import time
import torch
from PIL import Image
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM, VisualLatents, registered_coco_pixels
from graphbind.pretraining_pilot import PilotNotifications
from graphbind.latent_graph_reporting import render_semantic_graphs
from graphbind.schema import SceneGraph
from graphbind.symbolic_audit import symbolic_alignment

CONFIG = Path(__file__).resolve().parents[1] / 'configs/latent_graph_lm_pilot.json'


def run_preview(settings: dict) -> list[dict]:
    output = Path(settings['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(settings['cpu_threads'])
    torch.set_float32_matmul_precision('high')
    model = LatentGraphLM(settings['model_id'], settings['revision'], max_pixels=settings['max_pixels'],
        local_model_path=settings.get('local_model_path'))
    manifest = json.loads((Path(settings['source_run']) / 'cache_manifest.json').read_text())['splits']['val']
    selection = json.loads((Path(settings['source_run']) / 'selection.json').read_text())['splits']['val']
    notifier = PilotNotifications(output, settings['telegram'])
    records = []
    for index in [0, 64, 128]:
        row = torch.load(manifest[index], weights_only=True)
        example = row['example']
        if selection[index]['example']['id'] != example['id']:
            raise ValueError('Image hash registry and fixed validation selection differ')
        picture = registered_coco_pixels(example['image_path'], selection[index]['image_sha256'], output / 'pixels')
        name = example['id'].replace(':', '_')
        cache = output / 'vision' / f'{name}.pt'
        if cache.exists():
            latents = VisualLatents.load(cache)
        else:
            latents = model.encode_image(picture)
            latents.save(cache)
        artifact = output / f'{name}_correct.json'
        started = time.monotonic()
        model.progress_callback = lambda state: atomic_json(output / 'generation_progress.json', {'id': example['id'], **state})
        if artifact.exists():
            record = json.loads(artifact.read_text())
            if record['revision'] != model.revision or record['prompt_hash'] != model.prompt_hash:
                raise ValueError('Existing generation belongs to another pretrained revision/prompt')
            records.append(record)
            continue
        try:
            graph, text, tokens = model.generate(latents, chunk_tokens=settings['generation_chunk_tokens'],
                token_budget=settings['generation_token_budget'])
            record = {'id': example['id'], 'source': example['provenance']['dataset'],
                'image_path': str(picture), 'source_image_path': example['image_path'], 'revision': model.revision, 'prompt_hash': model.prompt_hash,
                'image_hash': latents.image_hash, 'vision_tokens': len(latents.pooled),
                'cached_vision_calls': model.last_vision_cache_calls, 'generated_tokens': len(tokens),
                'seconds': time.monotonic() - started, 'raw_text': text, 'prediction': graph.model_dump(),
                'symbolic_audit': symbolic_alignment(graph, SceneGraph.model_validate(example['graph']))}
            atomic_json(artifact, record)
            records.append(record)
            counts = record['symbolic_audit']['counts']
            print(json.dumps({'id': record['id'], 'seconds': record['seconds'], 'counts': counts}), flush=True)
            notifier.send(f"GraphBind pretrained autoregressive baseline: {record['id']}, {len(graph.nodes)} nodes/{len(graph.edges)} edges in {record['seconds']:.1f}s from cached visual embeddings only. Exact supplied-label overlap {counts['matched_label_nodes']}/{counts['supplied_nodes']}; positive-edge overlap {counts['matched_edges']}/{counts['supplied_edges']} (partial labels and synonyms limit this metric). No fine-tuning yet; strict graph reconstruction is a separate measured stage.")
        except Exception as error:
            atomic_json(output / f'{name}_failed.json', {'id': example['id'], 'error': str(error),
                'raw_text': model.last_generation.get('text'), 'revision': model.revision})
            raise
    atomic_json(output / 'pretrained_predictions.json', {'records': records, 'scope':
        'Frozen pretrained native visual-token-to-graph baseline on three fixed held-out images. No source labels/boxes/proposal inventory enter parsing. Graphs describe a partial semantic scope; all original discovery/source records remain unchanged. Not a trained autoencoder result or an exhaustive graph inventory.'})
    refined = []
    for index, record in enumerate(records):
        name = record['id'].replace(':', '_')
        artifact = output / f'{name}_refined.json'
        if artifact.exists():
            refined.append(json.loads(artifact.read_text()))
            continue
        latents = VisualLatents.load(output / 'vision' / f'{name}.pt')
        model.progress_callback = lambda state: atomic_json(output / 'generation_progress.json',
            {'id': record['id'], 'phase': 'inventory_conditioned_relations', **state})
        started = time.monotonic()
        graph, audit = model.refine_relations(latents, SceneGraph.model_validate(record['prediction']),
            chunk_tokens=settings['generation_chunk_tokens'], token_budget=settings['generation_token_budget'])
        supplied = torch.load(manifest[[0, 64, 128][index]], weights_only=True)['example']['graph']
        updated = {**record, 'prediction': graph.model_dump(), 'relation_refinement': audit,
            'relation_refinement_seconds': time.monotonic() - started,
            'symbolic_audit': symbolic_alignment(graph, SceneGraph.model_validate(supplied)),
            'review_scope': 'Fixed images used for prompt development and human inspection, not an untouched parser benchmark.'}
        atomic_json(artifact, updated)
        refined.append(updated)
        print(json.dumps({'id': record['id'], 'refined_nodes': len(graph.nodes), 'refined_edges': len(graph.edges)}), flush=True)
    atomic_json(output / 'pretrained_refined_predictions.json', {'records': refined,
        'scope': 'Pretrained native cached visual embeddings -> generated partial inventory -> inventory-conditioned relation proposals -> model self-review. All generated inventory nodes retained. All original discovery/source records retained separately. No graph truncation; self-review is not independent truth. Fixed images are development examples.'})
    render_semantic_graphs(refined, output / 'pretrained_semantic_graphs.png', 'Actual cached-embedding -> partial semantic graph (pretrained baseline)')
    notifier.send('GraphBind pretrained cached-embedding semantic graph baseline: three fixed development images, all generated inventory nodes retained. Relation proposals are conditioned on explicit object references and self-reviewed; these remain model predictions, not verified ground truth or a trained autoencoder result. Complete graphs in JSON/HTML; decoder MSE training uses only previously approved source annotations.', photo=output / 'pretrained_semantic_graphs.png')
    notifier.close()
    return refined


if __name__ == '__main__':
    run_preview(json.loads(CONFIG.read_text()))

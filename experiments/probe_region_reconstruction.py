from pathlib import Path
import json
import torch
import torch.nn.functional as F
from graphbind.backbones import SigLIP2Backbone
from graphbind.config import ModelConfig
from graphbind.image_data import atomic_json
from graphbind.region_pretraining_data import FrozenGraphFacts
from graphbind.region_training import load_region_checkpoint, load_row
from graphbind.schema import SceneGraph

CONFIG = Path(__file__).resolve().parents[1] / 'configs/region_pretraining_joint.json'


@torch.inference_mode()
def probe(settings: dict) -> dict:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    output = Path(settings['output_dir'])
    _, decoder, metadata = load_region_checkpoint(output / 'last.pt', 'cuda')
    decoder.eval()
    backbone = SigLIP2Backbone(ModelConfig(backbone='siglip2', backbone_tuning='frozen',
        backbone_revision=metadata['siglip_revision'])).cuda().eval()
    facts = FrozenGraphFacts(backbone, output / 'intervention_facts.pt', metadata['siglip_revision'])
    records = json.loads((output / 'post_joint_predictions.json').read_text())['records']
    paths = json.loads((output / 'cache_manifest.json').read_text())['splits']['val']
    results = []
    for record, index in zip(records, [0, settings['val_per_source'], settings['val_per_source'] * 2]):
        row = load_row(paths[index])
        if record['id'] != row['example'].id:
            raise ValueError('Fixed intervention images differ from the actual prediction gallery')
        graph = SceneGraph.model_validate(record['prediction'])
        generator = torch.Generator().manual_seed(settings['seed'])
        permutation = torch.randperm(len(graph.nodes), generator=generator).tolist()
        shuffled = {n.id: graph.nodes[i].id for n, i in zip(graph.nodes, permutation)}
        arms = {'original': graph,
            'reverse_edges': graph.model_copy(update={'edges': [e.model_copy(update={
                'source': e.target, 'target': e.source}) for e in graph.edges]}),
            'shuffle_property_bindings': graph.model_copy(update={'edges': [e.model_copy(update={
                'source': shuffled[e.source], 'target': shuffled[e.target]}) for e in graph.edges]}),
            'drop_edges': graph.model_copy(update={'edges': []}),
            'nodes_only': SceneGraph(nodes=[n.model_copy(update={'attributes': []}) for n in graph.nodes])}
        baseline, values = None, {}
        for name, changed in arms.items():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                embedding = decoder(changed, facts)
            embedding = embedding.float()
            if baseline is None:
                baseline = embedding.clone()
            values[name] = {'mse': float((embedding - row['target']).square().mean()),
                'embedding_cosine_to_original': float(F.cosine_similarity(embedding, baseline, dim=0)),
                'retained_nodes': len(changed.nodes), 'retained_edges': len(changed.edges)}
        results.append({'id': record['id'], 'source': record['source'], 'arms': values})
        print(json.dumps(results[-1]), flush=True)
    report = {'checkpoint': str(output / 'last.pt'), 'records': results,
        'scope': 'Post-training decoder interventions on exactly the three fixed actual prediction images. Fresh deterministic frozen-fact cache; no optimizer, no annotation negatives, no training export. Endpoint shuffling changes property-to-topology binding, not a consistent node renaming. Three images do not establish population-level causality or fidelity.'}
    atomic_json(output / 'reconstruction_interventions.json', report)
    return report


if __name__ == '__main__':
    probe(json.loads(CONFIG.read_text()))

from pathlib import Path
import json
import torch
from graphbind.feature_reconstruction import load_graph_feature_decoder
from graphbind.features import FeatureDataset
from graphbind.image_data import atomic_json, image_sha256

ROOT = Path(__file__).resolve().parents[1]
RUNS = [ROOT / 'runs' / f'graph_feature_probe_20261103_{revision}' for revision in ['v12', 'v13']]


def migrate_probe_metadata():
    reports = []
    for run in RUNS:
        for arm in ['pooled_full', 'pooled_nodes', 'spatial_full', 'spatial_nodes']:
            identity = json.loads((run / arm / 'identity.json').read_text())
            for checkpoint in ['best', 'last']:
                source, destination = run / arm / f'{checkpoint}.pt', run / arm / f'{checkpoint}_with_contract.pt'
                if destination.exists():
                    raise FileExistsError('Metadata migration exists; preserve it or choose a new destination')
                payload = torch.load(source, weights_only=True, map_location='cpu')
                settings = payload['settings']
                dataset = FeatureDataset(Path(settings['source_run']) / 'train.jsonl', 'tokens')
                for split in ['train', 'val']:
                    if image_sha256(Path(settings['source_run']) / f'{split}.jsonl') != identity[f'{split}_manifest']:
                        raise ValueError('Probe source manifest changed; refuse metadata migration')
                if image_sha256(settings['semantic_vectors']) != identity['semantics'] or payload['vocabulary_checksum'] != identity['vocabulary']:
                    raise ValueError('Probe semantic cache or vocabulary differs from recorded identity')
                channels = dataset[0]['tokens'].shape[-1]
                kind, view = arm.split('_')
                payload['format'] = 'graph_feature_decoder_v2'
                payload['feature_identity'] = dataset.identity
                payload['target_contract'] = {'kind': kind, 'grid_size': settings['grid_size'] if kind == 'spatial' else 1,
                    'channels': channels, 'normalization': 'l2_per_feature_vector', 'graph_input': view}
                torch.save(payload, destination)
                restored, _ = load_graph_feature_decoder(destination)
                maximum = max(float((v - restored.state_dict()[k]).abs().max()) for k, v in payload['model'].items())
                if maximum != 0:
                    raise ValueError('Metadata-only migration changed a model tensor')
                reports.append({'source': str(source), 'source_sha256': image_sha256(source), 'destination': str(destination),
                    'destination_sha256': image_sha256(destination), 'max_model_tensor_difference': maximum})
    report = {'checkpoints': reports, 'scope': 'Metadata-only standalone-decoder export. Original checkpoints remain unchanged. Resume historical training only with its matching archived source and training signature.'}
    atomic_json(ROOT / 'runs/reconstruction_research_20261103/metadata_migration.json', report)
    print(f'Migrated {len(reports)} checkpoint metadata contracts with unchanged model tensors')
    return report


if __name__ == '__main__':
    migrate_probe_metadata()

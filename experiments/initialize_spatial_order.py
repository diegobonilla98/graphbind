from dataclasses import replace
from pathlib import Path
import torch
from graphbind.autoencoder import ImageGraphAutoencoder
from graphbind.autoencoder_training import AutoencoderTrainConfig, load_autoencoder, save_autoencoder
from graphbind.image_data import atomic_json, image_sha256

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/pretraining_pilot_20261103_v5/last.pt'
OUTPUT = ROOT / 'runs/spatial_order_initialization_20261103'


def initialize_order_parser() -> Path:
    OUTPUT.mkdir(exist_ok=True)
    destination = OUTPUT / 'initial.pt'
    if destination.exists():
        raise FileExistsError('Spatial-order initialization exists; retain it or select a new output directory')
    torch.manual_seed(20261103)
    source, payload = load_autoencoder(SOURCE, 'cpu')
    if source.config.parser_kind != 'spatial_presence':
        raise ValueError('Explicit migration only supports spatial_presence to spatial_order')
    config = replace(source.config, parser_kind='spatial_order')
    migrated = ImageGraphAutoencoder(config, source.vocabulary, source.feature_dim)
    result = migrated.load_state_dict(source.state_dict(), strict=False)
    allowed = {f'{prefix}.order_head.{name}' for prefix in ['parser', 'reference_parser'] for name in ['weight', 'bias']}
    if set(result.missing_keys) != allowed or result.unexpected_keys:
        raise ValueError(f'Unexpected migration difference: {result}')
    migrated.anchor_parser()
    optimizer = torch.optim.AdamW(migrated.parser.parameters(), lr=.0005)
    configuration = AutoencoderTrainConfig(model=config, input_kind='tokens', decoder_epochs=0, parser_epochs=1, joint_epochs=0)
    save_autoencoder(destination, migrated, configuration, optimizer, 0, 0, float('inf'),
        payload['target_mean'], payload['target_variance'], 'explicit_spatial_order_initialization',
        payload['feature_identity'], payload['cache_signature'])
    report = {'source': str(SOURCE), 'source_sha256': image_sha256(SOURCE), 'destination': str(destination),
        'destination_sha256': image_sha256(destination), 'new_parameters': sorted(allowed),
        'new_head_initialization': 'zero offsets to fixed image-plane reference centers',
        'vocabulary_checksum': migrated.vocabulary.fingerprint(),
        'scope': 'Explicit architecture migration; all shared parameter tensors retained exactly. Spatial logits now use an ordered scalar representation, not the old independent predicate heads. No training steps or target-box supervision.'}
    atomic_json(OUTPUT / 'migration.json', report)
    print(report)
    return destination


if __name__ == '__main__':
    initialize_order_parser()

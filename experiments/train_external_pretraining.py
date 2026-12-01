from pathlib import Path
import json
from graphbind.autoencoder_training import AutoencoderTrainConfig, train_autoencoder

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / 'configs/pretraining_data.json'


def train():
    settings = json.loads(SETTINGS.read_text())
    data = ROOT / settings['output_dir']
    if not settings['allow_training']:
        raise RuntimeError('Training remains disabled pending the source-example/quality review required by AGENTS.md. Review runs/pretraining_review_20261103/index.html and docs/PRETRAINING.md before enabling it.')
    config = AutoencoderTrainConfig.load(data / 'parser_pretraining_config.json')
    audit = json.loads((data / 'audit.json').read_text())
    for split, path in [('train', config.train_path), ('val', config.val_path)]:
        expected = audit['splits'][split]['fully_in_vocabulary_records']
        with Path(path).open() as handle:
            observed = sum(1 for _ in handle)
        if observed != expected:
            raise ValueError(f'{split} feature manifest has {observed} records, expected {expected}; preview features are not the full corpus')
    return train_autoencoder(config)


if __name__ == '__main__':
    train()

from datetime import datetime, timezone
from pathlib import Path
from graphbind.autoencoder_training import AutoencoderTrainConfig, train_autoencoder

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/image_autoencoder.json"
RESUME_PATH = None

if __name__ == "__main__":
    config = AutoencoderTrainConfig.load(CONFIG_PATH)
    config.resume_path = RESUME_PATH
    if RESUME_PATH is None:
        config.output_dir = str(Path(config.output_dir) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    else:
        config.output_dir = str(Path(RESUME_PATH).resolve().parent)
    for name in ["train_path", "val_path", "vocabulary_path", "output_dir"]:
        value = Path(getattr(config, name))
        setattr(config, name, str(value if value.is_absolute() else ROOT / value))
    if config.joint_train_path and not Path(config.joint_train_path).is_absolute():
        config.joint_train_path = str(ROOT / config.joint_train_path)
    train_autoencoder(config)

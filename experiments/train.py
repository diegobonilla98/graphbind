from pathlib import Path
from graphbind.config import TrainConfig
from graphbind.training import train

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "siglip2_so400m.json"
MODE = "strict"
RESUME_PATH = None

if __name__ == "__main__":
    config = TrainConfig.load(CONFIG_PATH)
    config.model.mode = MODE
    config.resume_path = RESUME_PATH
    for name in ["train_path", "val_path", "vocabulary_path", "output_dir"]:
        value = Path(getattr(config, name))
        if not value.is_absolute():
            setattr(config, name, str(ROOT / value))
    train(config)

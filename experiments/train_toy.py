from pathlib import Path
import torch
from graphbind.config import TrainConfig
from graphbind.training import train

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "tiny.json"
THREADS = 2

if __name__ == "__main__":
    torch.set_num_threads(THREADS)
    config = TrainConfig.load(CONFIG_PATH)
    for name in ["train_path", "val_path", "vocabulary_path", "output_dir"]:
        setattr(config, name, str(ROOT / getattr(config, name)))
    train(config)

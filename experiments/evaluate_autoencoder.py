from pathlib import Path
import json
from torch.utils.data import DataLoader
from graphbind.autoencoder_training import evaluate_autoencoder, load_autoencoder
from graphbind.features import FeatureDataset, collate_features
from graphbind.image_data import atomic_json
from graphbind.training import select_device

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs/image_autoencoder/SELECT_RUN/best.pt"
DATASET = ROOT / "data/image_autoencoder/features/test.jsonl"
OUTPUT = ROOT / "runs/image_autoencoder/SELECT_RUN/test_metrics.json"
DEVICE = "auto"
BATCH_SIZE = 32

if __name__ == "__main__":
    model, metadata = load_autoencoder(CHECKPOINT, select_device(DEVICE))
    config = metadata["config"]
    data = FeatureDataset(DATASET, config["input_kind"], config["normalize_targets"])
    if data.signature != metadata["cache_signature"]:
        raise ValueError("Test features use a different frozen backbone")
    loader = DataLoader(data, batch_size=BATCH_SIZE, collate_fn=collate_features)
    result = evaluate_autoencoder(model, loader, metadata["target_mean"], OUTPUT.with_suffix(".graphs.jsonl"))
    atomic_json(OUTPUT, result)
    print(json.dumps(result, indent=2))

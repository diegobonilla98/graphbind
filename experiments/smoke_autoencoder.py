from datetime import datetime, timezone
from pathlib import Path
import json
import torch
from graphbind.autoencoder_training import AutoencoderTrainConfig, load_autoencoder, train_autoencoder
from graphbind.backbones import TinyBackbone
from graphbind.config import ModelConfig
from graphbind.data import read_examples
from graphbind.features import cache_image_features, write_feature_manifest
from graphbind.image_data import ImageGraphExample
from graphbind.toy import make_toy_dataset

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/smoke_autoencoder" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
SEED = 17
THREADS = 1

def run_smoke():
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    make_toy_dataset(OUTPUT / "images", max_families=24, renderings=1)
    model_config = ModelConfig(backbone="tiny", backbone_tuning="frozen", dim=32, heads=4,
        max_nodes=3, parser_layers=1, graph_layers=1, output_dim=32, semantic_initialization=False)
    backbone = TinyBackbone(model_config)
    for split in ["train", "val"]:
        unique = {}
        for row in read_examples(OUTPUT / "images" / f"{split}.jsonl"):
            unique.setdefault(row.image_path, row)
        examples = [ImageGraphExample(id=r.id, image_path=r.image_path, source_group=r.source_group,
                    split=split, graph=r.image_graph) for r in list(unique.values())[:6]]
        records = cache_image_features(backbone, examples, OUTPUT / "features", store_tokens=True, amp=False)
        write_feature_manifest(OUTPUT / f"{split}.jsonl", records)
    config = AutoencoderTrainConfig(train_path=str(OUTPUT / "train.jsonl"), val_path=str(OUTPUT / "val.jsonl"),
        vocabulary_path=str(OUTPUT / "images/vocabulary.json"), output_dir=str(OUTPUT / "model"),
        model=model_config, batch_size=3, decoder_epochs=1, parser_epochs=1, joint_epochs=1,
        max_epochs_this_run=2, policy_samples=2, amp=False, device="cpu")
    train_autoencoder(config)
    config.resume_path = str(OUTPUT / "model/last.pt")
    config.max_epochs_this_run = None
    train_autoencoder(config)
    _, state = load_autoencoder(config.resume_path)
    assert state["epoch"] == 3
    rows = [json.loads(line) for line in (OUTPUT / "model/metrics.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in rows] == ["decoder", "parser", "joint"]
    final = rows[-1]["validation"]
    assert final["json_roundtrip_max_abs_error"] < 3e-6
    assert final["permutation_max_abs_error"] < 3e-6
    print(json.dumps({"scope": "Offline pipeline and resume smoke; no generalization claim", "output": str(OUTPUT), "validation": final}, indent=2))

if __name__ == "__main__":
    run_smoke()

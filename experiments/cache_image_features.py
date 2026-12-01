from pathlib import Path
import torch
from graphbind.backbones import make_backbone
from graphbind.config import ModelConfig
from graphbind.features import cache_image_features, write_feature_manifest
from graphbind.image_data import ImageGraphExample, ImageSource, read_image_rows
from graphbind.schema import SceneGraph
from graphbind.training import select_device

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/image_autoencoder"
OUTPUT = DATA / "features"
BACKBONE = ModelConfig(backbone_tuning="frozen")
STORE_PATCH_TOKENS = False
CACHE_UNLABELED_TRAIN = False
BATCH_SIZE = 8
DEVICE = "auto"
SEED = 17

if __name__ == "__main__":
    torch.manual_seed(SEED)
    model = make_backbone(BACKBONE).to(select_device(DEVICE)).eval()
    for split in ["train", "val", "test"]:
        rows = read_image_rows(DATA / f"{split}.jsonl")
        records = cache_image_features(model, rows, OUTPUT / "cache", STORE_PATCH_TOKENS, BATCH_SIZE)
        write_feature_manifest(OUTPUT / f"{split}.jsonl", records)
        print({"split": split, "examples": len(records)})
    if CACHE_UNLABELED_TRAIN:
        sources = read_image_rows(DATA / "sources.jsonl", ImageSource)
        examples = [ImageGraphExample(id=s.id, image_path=s.image_path, source_group=s.source_group,
                    split="train", graph=SceneGraph(nodes=[]), provenance={"annotation_status": "unlabeled"})
                    for s in sources if s.split == "train"]
        records = cache_image_features(model, examples, OUTPUT / "cache", STORE_PATCH_TOKENS, BATCH_SIZE)
        write_feature_manifest(OUTPUT / "unlabeled_train.jsonl", records)

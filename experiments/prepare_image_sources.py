from pathlib import Path
import json
from graphbind.image_data import write_image_rows
from graphbind.image_sources import prepare_coco_sources

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = Path("/mnt/hdd/coco2017/annotations/instances_train2017.json")
IMAGES = Path("/mnt/hdd/coco2017/train2017")
LEGACY_GRAPHS = Path("/mnt/hdd/ImageCOCOGraph/graph_dataset")
OUTPUT = ROOT / "data/image_autoencoder/sources.jsonl"
IMAGES_TO_SELECT = 5000
MAX_OBJECTS = 32
SEED = 17

if __name__ == "__main__":
    if OUTPUT.exists():
        raise FileExistsError("Source manifest exists; choose a fresh output path to change the corpus")
    rows = prepare_coco_sources(ANNOTATIONS, IMAGES, IMAGES_TO_SELECT, SEED, LEGACY_GRAPHS, MAX_OBJECTS)
    write_image_rows(OUTPUT, rows)
    print(json.dumps({"selected": len(rows), "splits": {s: sum(r.split == s for r in rows) for s in ["train", "val", "test"]},
                      "legacy_drafts": sum(r.legacy_draft is not None for r in rows)}, indent=2))

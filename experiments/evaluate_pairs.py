from pathlib import Path
import json
import torch
from graphbind.evaluation import two_by_two_metrics
from graphbind.inference import GraphBindRetriever
from graphbind.training import select_device

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs" / "graphbind" / "best.pt"
PAIRS_PATH = ROOT / "data" / "composition_pairs.jsonl"
OUTPUT_PATH = ROOT / "runs" / "graphbind" / "composition_metrics.json"
DEVICE = "auto"

if __name__ == "__main__":
    retriever = GraphBindRetriever(CHECKPOINT, select_device(DEVICE))
    rows = [json.loads(line) for line in PAIRS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    scores, details = [], []
    for row in rows:
        if len(row["images"]) != 2 or len(row["captions"]) != 2:
            raise ValueError("Each benchmark record must contain exactly two images and two captions, with diagonal matches")
        paths = [Path(path) if Path(path).is_absolute() else PAIRS_PATH.parent / path for path in row["images"]]
        images, image_graphs = retriever.encode_images(paths)
        texts, text_graphs = retriever.encode_texts(row["captions"])
        matrix = images @ texts.T
        scores.append(matrix)
        details.append({"id": row["id"], "scores": matrix.tolist(), "image_graphs": [g.model_dump() for g in image_graphs], "text_graphs": [g.model_dump() for g in text_graphs]})
    if not scores:
        raise ValueError("Empty pair benchmark")
    result = two_by_two_metrics(torch.stack(scores))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    OUTPUT_PATH.with_suffix(".details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

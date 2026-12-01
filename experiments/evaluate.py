from pathlib import Path
import json
from torch.utils.data import DataLoader
from graphbind.checkpoint import read_checkpoint
from graphbind.data import GraphCollator, GraphDataset, audit_vocabulary, read_examples
from graphbind.evaluation import evaluate_model
from graphbind.training import select_device

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs" / "graphbind" / "best.pt"
DATASET = ROOT / "data" / "test.jsonl"
OUTPUT = ROOT / "runs" / "graphbind" / "test_metrics.json"
BATCH_SIZE = 8
MAX_NEGATIVES_PER_EXAMPLE = 8
DEVICE = "auto"

if __name__ == "__main__":
    model, payload = read_checkpoint(CHECKPOINT, select_device(DEVICE))
    rows = read_examples(DATASET)
    audit_vocabulary(rows, model.vocabulary, model.config.max_nodes)
    loader = DataLoader(GraphDataset(rows), batch_size=BATCH_SIZE, collate_fn=GraphCollator(model.backbone, MAX_NEGATIVES_PER_EXAMPLE))
    metrics = evaluate_model(model, loader, OUTPUT.with_suffix(".graphs.jsonl"))
    OUTPUT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

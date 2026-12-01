from pathlib import Path
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from graphbind.backbones import SigLIP2Backbone
from graphbind.config import ModelConfig
from graphbind.data import GraphCollator, GraphDataset, read_examples
from graphbind.evaluation import retrieval_metrics
from graphbind.training import select_device

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "google/siglip2-so400m-patch16-384"
REVISION = None
DATASET = ROOT / "data" / "test.jsonl"
OUTPUT = ROOT / "runs" / "pretrained_baseline.json"
BATCH_SIZE = 8
DEVICE = "auto"

if __name__ == "__main__":
    device = select_device(DEVICE)
    backbone = SigLIP2Backbone(ModelConfig(backbone_id=MODEL_ID, backbone_revision=REVISION, backbone_tuning="frozen")).to(device).eval()
    rows = read_examples(DATASET)
    loader = DataLoader(GraphDataset(rows), batch_size=BATCH_SIZE, collate_fn=GraphCollator(backbone, max_negatives_per_example=8))
    image_vectors, text_vectors, groups, margins = [], [], [], []
    with torch.inference_mode():
        for batch in loader:
            image = F.normalize(backbone.image({k: v.to(device) for k, v in batch["images"].items()}).pooled.float(), dim=-1)
            text = F.normalize(backbone.text({k: v.to(device) for k, v in batch["texts"].items()}).pooled.float(), dim=-1)
            image_vectors.append(image.cpu())
            text_vectors.append(text.cpu())
            groups.extend(batch["groups"])
            if batch["negative_texts"] is not None:
                negative = F.normalize(backbone.text({k: v.to(device) for k, v in batch["negative_texts"].items()}).pooled.float(), dim=-1)
                owners = batch["negative_owners"].to(device)
                margins.extend(((image[owners] * text[owners]).sum(-1) - (image[owners] * negative).sum(-1)).cpu().tolist())
    metrics = retrieval_metrics(torch.cat(image_vectors), torch.cat(text_vectors), groups)
    if margins:
        values = torch.tensor(margins)
        metrics["counterfactual_accuracy"] = float((values > 1e-7).float().mean())
        metrics["counterfactual_tie_fraction"] = float((values.abs() <= 1e-7).float().mean())
        metrics["counterfactual_pairs"] = len(values)
    metrics.update({"model_id": MODEL_ID, "resolved_revision": backbone.resolved_revision, "baseline": "unmodified_pretrained_pooled_features_no_new_projection"})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

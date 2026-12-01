from pathlib import Path
import json
import platform
import time
import torch
from graphbind.config import ModelConfig, TrainConfig
from graphbind.data import GraphCollator, read_examples
from graphbind.evaluation import bottleneck_audit, retrieval_metrics
from graphbind.model import GraphBind
from graphbind.schema import Vocabulary
from graphbind.toy import make_toy_dataset
from graphbind.training import training_objective

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "smoke"
STEPS = 320
ANNEAL_STEPS = 600
SEED = 17
THREADS = 1


def run_smoke():
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    start = time.monotonic()
    counts = make_toy_dataset(OUTPUT / "data", max_families=24, renderings=1, seed=SEED)
    rows = read_examples(OUTPUT / "data" / "train.jsonl")
    selected, groups = [], set()
    for row in rows:
        if row.group_id not in groups:
            selected.append(row)
            groups.add(row.group_id)
        if len(selected) == 6:
            break
    vocabulary = Vocabulary.load(OUTPUT / "data" / "vocabulary.json")
    model_config = ModelConfig(backbone="tiny", backbone_tuning="full", dim=32, heads=4, max_nodes=3, parser_layers=1, graph_layers=1, output_dim=32, semantic_initialization=False)
    config = TrainConfig(model=model_config, graph_warmup_epochs=180, joint_ramp_epochs=120, graph_weight=2.0, oracle_weight=0.3, counterfactual_weight=1.0, amp=False)
    model = GraphBind(model_config, vocabulary)
    batch = GraphCollator(model.backbone)(selected)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    checkpoints = []
    first = None
    for step in range(STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = training_objective(model, batch, config, step, temperature=max(0.4, 1 - step / ANNEAL_STEPS))
        if first is None:
            first = metrics
        if not torch.isfinite(loss):
            raise FloatingPointError("Smoke objective became nonfinite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 50 == 0 or step == STEPS - 1:
            checkpoints.append({"step": step, **metrics})
            print(json.dumps(checkpoints[-1]), flush=True)
    model.eval()
    with torch.no_grad():
        image = model.encode_image(batch["images"])
        text = model.encode_text(batch["texts"])
        negative = model.encode_text(batch["negative_texts"])
        owners = batch["negative_owners"]
        margins = (image.embedding[owners] * text.embedding[owners]).sum(-1) - (image.embedding[owners] * negative.embedding).sum(-1)
    audit = bottleneck_audit(model, image.graph, image.embedding)
    result = {
        "scope": "CPU in-sample procedural-shape overfit diagnostic; not real-image or held-out performance",
        "pretrained_weights_used": False,
        "teacher_calls": 0,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
        "steps": STEPS,
        "examples": len(selected),
        "dataset_sizes": counts,
        "seconds": time.monotonic() - start,
        "first": first,
        "last": checkpoints[-1],
        "in_sample_retrieval": retrieval_metrics(image.embedding, text.embedding, batch["groups"]),
        "in_sample_counterfactual_accuracy": float((margins > 1e-7).float().mean()),
        "in_sample_counterfactual_margins": margins.tolist(),
        "bottleneck_audit": audit,
        "trace": checkpoints,
    }
    if not result["last"]["graph_supervision"] < result["first"]["graph_supervision"] * 0.7:
        raise AssertionError("The tiny model did not reduce its graph supervision loss enough")
    if audit["json_roundtrip_max_abs_error"] > 3e-6 or audit["permutation_max_abs_error"] > 3e-6:
        raise AssertionError("Bottleneck invariant failed")
    result["predicted_image_graphs"] = [g.model_dump() for g in image.graph.to_graphs(vocabulary)]
    result["predicted_text_graphs"] = [g.model_dump() for g in text.graph.to_graphs(vocabulary)]
    result["captions"] = [row.caption for row in selected]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "smoke_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run_smoke()

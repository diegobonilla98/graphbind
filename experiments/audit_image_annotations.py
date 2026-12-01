from collections import defaultdict
from pathlib import Path
import json
from scipy.optimize import linear_sum_assignment
import numpy as np
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel
from graphbind.image_annotation import PIPELINE_VERSION, annotate_images
from graphbind.image_data import ImageSource, atomic_json, read_image_rows
from graphbind.schema import Node, Vocabulary


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / f"runs/annotation_review_v{PIPELINE_VERSION}_20261102"
BASELINE = ROOT / "runs/image_autoencoder_pilot_20261102/annotations"
COCO_ANNOTATIONS = Path("/mnt/hdd/coco2017/annotations/instances_train2017.json")
ALLOW_PAID_API_CALLS = False
MAX_CALLS = 40
MAX_USD = 1.0
WORKERS = 4
RELIABLE_BOX_CLASSES = {"giraffe", "zebra", "vase"}


def box_iou(first, second) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    a = (first[2] - first[0]) * (first[3] - first[1])
    b = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / max(1e-12, a + b - intersection)


def box_agreement(examples: list, references: dict) -> dict:
    matches, missed = [], []
    for row in examples:
        for label in sorted(RELIABLE_BOX_CLASSES):
            truth = [n for n in references[row.id] if n.label == label]
            predicted = [n for n in row.graph.nodes if n.label == label and n.box is not None]
            if not truth:
                continue
            if not predicted:
                missed.extend({"id": row.id, "label": label} for _ in truth)
                continue
            scores = np.array([[box_iou(t.box, p.box) for p in predicted] for t in truth])
            first, second = linear_sum_assignment(-scores)
            matches.extend({"id": row.id, "label": label, "reference_id": truth[i].id,
                            "predicted_id": predicted[j].id, "iou": float(scores[i, j])} for i, j in zip(first, second))
            missed.extend({"id": row.id, "label": label} for i in range(len(truth)) if i not in first)
    return {"scope": "Exploratory proposal agreement on four development images, not independent detector accuracy. COCO proposals are visible to the grounded variant.",
            "matches": matches, "missed_references": missed,
            "mean_matched_iou": sum(m["iou"] for m in matches) / max(1, len(matches))}


def run_audit(allow_paid_calls: bool = False) -> dict:
    baseline = [row for split in ["train", "val", "test"] for row in read_image_rows(BASELINE / f"{split}.jsonl")]
    image_ids = {int(Path(row.image_path).stem) for row in baseline}
    coco = json.loads(COCO_ANNOTATIONS.read_text())
    sizes = {i["id"]: (i["width"], i["height"]) for i in coco["images"] if i["id"] in image_ids}
    names = {c["id"]: c["name"] for c in coco["categories"]}
    proposals = defaultdict(list)
    for annotation in coco["annotations"]:
        id_ = annotation["image_id"]
        if id_ not in image_ids or annotation.get("iscrowd"):
            continue
        x, y, width, height = annotation["bbox"]
        w, h = sizes[id_]
        box = (max(0., x / w), max(0., y / h), min(1., (x + width) / w), min(1., (y + height) / h))
        proposals[id_].append(Node(id=f"coco{annotation['id']}", label=names[annotation["category_id"]], box=box))
    del coco
    references = {row.id: proposals[int(Path(row.image_path).stem)] for row in baseline}
    vocabulary = Vocabulary.load(ROOT / "configs/image_ontology.json")
    ledger = RequestLedger(OUTPUT / "budget.sqlite3", MAX_CALLS, MAX_USD, requests_per_minute=60)
    teacher = StructuredImageTeacher(TeacherModel(), ledger, OUTPUT / "cache", allow_paid_calls=allow_paid_calls)
    variants = {"v1_legacy_draft": box_agreement(baseline, references)}
    for variant, grounding in [(f"v{PIPELINE_VERSION}_image_only", False), (f"v{PIPELINE_VERSION}_coco_grounded", True)]:
        sources = [ImageSource(id=row.id, image_path=row.image_path, source_group=row.source_group,
                              split=row.split, proposals=references[row.id] if grounding else []) for row in baseline]
        result = annotate_images(sources, teacher, teacher, vocabulary, OUTPUT / variant, workers=WORKERS)
        rows = [r for split in ["train", "val", "test"] if (OUTPUT / variant / f"{split}.jsonl").read_text().strip()
                for r in read_image_rows(OUTPUT / variant / f"{split}.jsonl")]
        variants[variant] = {**box_agreement(rows, references), "annotation_run": result}
    report = {"scope": "Development annotation audit, not training or a held-out benchmark. No ontology changes and no human approval.",
              "variants": variants, "budget": ledger.summary()}
    atomic_json(OUTPUT / "comparison.json", report)
    return report


if __name__ == "__main__":
    if not ALLOW_PAID_API_CALLS:
        raise SystemExit("Set ALLOW_PAID_API_CALLS=True after reviewing the small development audit budget")
    print(json.dumps(run_audit(ALLOW_PAID_API_CALLS), indent=2))

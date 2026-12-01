from pathlib import Path
import hashlib
import json
import os
from graphbind.teacher import GeminiTeacher, TeacherBudgetExceeded, annotate_example

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "raw.jsonl"
OUTPUT = ROOT / "data" / "annotated.jsonl"
CACHE = ROOT / ".cache" / "teacher"
MODEL = "gemini-3.8-flash"
ALLOW_PAID_API_CALLS = False
MAX_TOTAL_REQUESTS = 100
MAX_IMAGES = 10
MAX_NODES = 24

if __name__ == "__main__":
    if not ALLOW_PAID_API_CALLS:
        raise SystemExit("Set ALLOW_PAID_API_CALLS=True after reviewing the input and persistent request budget. Set GEMINI_API_KEY in the environment.")
    teacher = GeminiTeacher(model=MODEL, cache_dir=CACHE, max_calls=MAX_TOTAL_REQUESTS)
    rows = [json.loads(line) for line in INPUT.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Raw manifest IDs must be unique")
    shard_dir = OUTPUT.parent / "annotation_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    planned = []
    for row in rows:
        path = Path(row["image_path"])
        path = path if path.is_absolute() else INPUT.parent / path
        image_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        signature = json.dumps({"row": row, "image_hash": image_hash, "model": MODEL, "max_nodes": MAX_NODES, "pipeline_version": 1}, sort_keys=True)
        shard_key = hashlib.sha256(signature.encode()).hexdigest()
        planned.append((row, path, shard_dir / f"{shard_key}.json"))
    count = 0
    for row, image_path, shard in planned:
        if shard.exists():
            continue
        if count >= MAX_IMAGES:
            break
        count += 1
        try:
            annotated = annotate_example(teacher, image_path, row["caption"], row["id"], row.get("source_group"), max_nodes=MAX_NODES)
        except TeacherBudgetExceeded:
            print("Persistent request budget reached. Cached requests remain reusable.")
            break
        except (ValueError, RuntimeError, OSError) as error:
            with OUTPUT.with_suffix(".errors.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"id": row["id"], "error": str(error)}) + "\n")
            continue
        temporary = shard.with_suffix(".tmp")
        temporary.write_text(json.dumps({"source_id": row["id"], "rows": [e.model_dump() for e in annotated]}, indent=2), encoding="utf-8")
        os.replace(temporary, shard)
        print(json.dumps({"id": row["id"], "accepted_rows": len(annotated), "persistent_requests": teacher.calls}), flush=True)
    temporary_output = OUTPUT.with_suffix(".tmp")
    with temporary_output.open("w", encoding="utf-8") as handle:
        for row, image_path, shard in planned:
            if shard.exists():
                for example in json.loads(shard.read_text(encoding="utf-8"))["rows"]:
                    handle.write(json.dumps(example) + "\n")
    os.replace(temporary_output, OUTPUT)

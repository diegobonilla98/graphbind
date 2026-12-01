from pathlib import Path
import json
import time
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel
from graphbind.image_data import atomic_json
from graphbind.region_completion import complete_regions


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/region_completion.json"


def run_completion(config_path: Path = CONFIG):
    settings = json.loads(config_path.read_text())
    output = ROOT / settings["output_dir"]
    ledger = RequestLedger(ROOT / settings["ledger_path"], settings["max_calls"], settings["max_usd"], settings["requests_per_minute"])
    teacher = StructuredImageTeacher(TeacherModel(**settings["teacher"]), ledger, ROOT / settings["cache_dir"],
        max_output_tokens=settings["max_output_tokens"], allow_paid_calls=settings["allow_paid_calls"], timeout=300)
    label_teacher = StructuredImageTeacher(TeacherModel(**{**settings["teacher"], "reasoning_effort": settings["crop_reasoning_effort"]}),
        ledger, ROOT / settings["cache_dir"], max_output_tokens=settings["max_output_tokens"],
        allow_paid_calls=settings["allow_paid_calls"], timeout=300)
    rows = []
    for image_id in settings["image_ids"]:
        started = time.perf_counter()
        record = json.loads((ROOT / settings["discovery_dir"] / f"{image_id}.json").read_text())
        result = complete_regions(record, teacher, output / image_id, settings["batch_size"], settings["workers"], label_teacher)
        atomic_json(output / f"{image_id}.json", result)
        row = {"image": image_id, "nodes": len(result["graph"]["nodes"]), "edges": len(result["graph"]["edges"]),
            "input_regions": len(record["regions"]), "unknow": sum(n["label"] == "unknow" for n in result["graph"]["nodes"]),
            "seconds": time.perf_counter() - started}
        rows.append(row)
        atomic_json(output / "summary.json", {"images": rows, "budget": ledger.summary(), "settings": settings})
        print(json.dumps(row), flush=True)
    return rows


if __name__ == "__main__":
    run_completion()

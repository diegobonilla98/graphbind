from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import time
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel
from graphbind.graph_completion import complete_discovery
from graphbind.image_data import atomic_json


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/graph_completion.json"


def run_completion(config_path: str | Path = CONFIG) -> dict:
    settings = json.loads(Path(config_path).read_text())
    paths = {key: ROOT / settings[key] for key in ["discovery_dir", "output_dir", "cache_dir", "ledger_path"]}
    ledger = RequestLedger(paths["ledger_path"], settings["max_calls"], settings["max_usd"], settings["requests_per_minute"])
    teacher = StructuredImageTeacher(TeacherModel(**settings["teacher"]), ledger, paths["cache_dir"],
        max_output_tokens=settings["max_output_tokens"], allow_paid_calls=settings["allow_paid_calls"], timeout=300)
    inputs = sorted(paths["discovery_dir"].glob("*.json"))[:settings["max_images"]]
    if not inputs:
        raise ValueError("No discovery records; run the GPU discovery pilot first")

    def process(path):
        started = time.perf_counter()
        result = complete_discovery(json.loads(path.read_text()), teacher, teacher if settings["review"] else None)
        atomic_json(paths["output_dir"] / path.name, result)
        annotation = result["annotation"]
        return {"image": path.stem, "nodes": len(annotation["nodes"]), "edges": len(annotation["edges"]),
            "unknow": sum(n["label"] == "unknow" for n in annotation["nodes"]),
            "input_regions": result["provenance"]["region_coverage"], "seconds": time.perf_counter() - started}

    rows, errors = [], []
    with ThreadPoolExecutor(max_workers=settings["workers"]) as pool:
        futures = {pool.submit(process, path): path for path in inputs}
        for future in as_completed(futures):
            try:
                row = future.result()
                rows.append(row)
                print(json.dumps(row), flush=True)
            except (ValueError, RuntimeError) as error:
                errors.append({"image": futures[future].stem, "error": str(error)})
                print(json.dumps(errors[-1]), flush=True)
    summary = {"images": rows, "errors": errors, "budget": ledger.summary(), "settings": settings}
    atomic_json(paths["output_dir"] / "summary.json", summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_completion(), indent=2))

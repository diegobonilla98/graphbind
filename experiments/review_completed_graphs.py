from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel
from graphbind.graph_review import review_animal_age_claims, review_graph
from graphbind.image_data import atomic_json


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/region_completion.json"


def run_review():
    settings = json.loads(CONFIG.read_text())
    output = ROOT / settings["output_dir"]
    ledger = RequestLedger(ROOT / settings["ledger_path"], settings["max_calls"], settings["max_usd"], settings["requests_per_minute"])
    teacher = StructuredImageTeacher(TeacherModel(**settings["teacher"]), ledger, ROOT / settings["cache_dir"],
        max_output_tokens=settings["max_output_tokens"], allow_paid_calls=settings["allow_paid_calls"], timeout=300)
    paths = [p for p in output.glob("*.json") if p.stem != "summary"]

    def process(path):
        result = review_graph(json.loads(path.read_text()), teacher)
        result = review_animal_age_claims(result, teacher)
        previous = output / "reviewed" / path.name
        history = output / "reviewed_initial" / path.name
        if previous.exists() and not history.exists():
            atomic_json(history, json.loads(previous.read_text()))
        atomic_json(output / "reviewed" / path.name, result)
        corrections = result["visual_review"]["corrections"]
        row = {"image": path.stem, "node_updates": len(corrections["node_updates"]),
            "removed_edges": len(corrections["remove_edges"]), "added_edges": len(corrections["add_edges"])}
        print(json.dumps(row), flush=True)
        return row

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(process, paths))
    atomic_json(output / "reviewed" / "summary.json", {"images": rows, "budget": ledger.summary()})


if __name__ == "__main__":
    run_review()

from pathlib import Path
import json
from graphbind.dataset_audit import audit_record
from graphbind.image_data import atomic_json
from experiments.preview_completed_graphs import preview


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/dataset_pilot.json"


def run_audit(config_path: Path=CONFIG):
    settings=json.loads(config_path.read_text());output=ROOT/settings["output_dir"]
    results=[]
    for path in sorted((output/settings.get("export_stage","reviewed")).glob("*.json")):
        record=json.loads(path.read_text());result={"id":path.stem,**audit_record(record)}
        results.append(result)
        preview(path,output/"previews")
    report={"images":results,"completed":len(results),"requested":settings["sample_size"],
        "images_with_conflicts":sum(bool(r["conflicts"]) for r in results),
        "scope":"Assistant/model-audited development records; not human-approved training data"}
    atomic_json(output/"audit.json",report)
    print(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    run_audit()

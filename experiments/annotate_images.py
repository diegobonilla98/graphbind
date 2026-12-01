from pathlib import Path
import json
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel
from graphbind.image_annotation import annotate_images
from graphbind.image_data import ImageSource, read_image_rows
from graphbind.schema import Vocabulary

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/image_annotation.json"

def run_annotation(config_path: str | Path):
    config = json.loads(Path(config_path).read_text())
    if not config["allow_paid_calls"]:
        raise SystemExit("Review the source manifest and budget, then set allow_paid_calls=true to run annotation")
    paths = {k: Path(config[k]) if Path(config[k]).is_absolute() else ROOT / config[k]
             for k in ["sources_path", "vocabulary_path", "output_dir", "cache_dir", "ledger_path"]}
    sources = read_image_rows(paths["sources_path"], ImageSource)[:config["max_images"]]
    ledger = RequestLedger(paths["ledger_path"], config["max_calls"], config["max_usd"], config["requests_per_minute"])
    teachers = [StructuredImageTeacher(TeacherModel(**config[role]), ledger, paths["cache_dir"],
                allow_paid_calls=config["allow_paid_calls"], max_output_tokens=config["max_output_tokens"])
                for role in ["generator", "reviewer"]]
    return annotate_images(sources, *teachers, Vocabulary.load(paths["vocabulary_path"]), paths["output_dir"], config["workers"], config["max_nodes"])

if __name__ == "__main__":
    print(json.dumps(run_annotation(CONFIG_PATH), indent=2))

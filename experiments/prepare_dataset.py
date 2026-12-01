from pathlib import Path
import json
from graphbind.data import audit_vocabulary, read_examples, validate_split, write_examples
from graphbind.schema import Vocabulary
from graphbind.splitting import grouped_split

ROOT = Path(__file__).resolve().parents[1]
ANNOTATED = ROOT / "data" / "annotated.jsonl"
OUTPUT = ROOT / "data"
TRAIN_FRACTION = 0.8
VAL_FRACTION = 0.1
SEED = 17
CURATED_VOCABULARY = None
MAX_NODES = 24

if __name__ == "__main__":
    examples = read_examples(ANNOTATED)
    splits = grouped_split(examples, TRAIN_FRACTION, VAL_FRACTION, SEED)
    vocabulary = Vocabulary.load(CURATED_VOCABULARY) if CURATED_VOCABULARY else Vocabulary.from_examples(splits["train"])
    audits = {name: audit_vocabulary(rows, vocabulary, MAX_NODES) for name, rows in splits.items()}
    validate_split(splits["train"], splits["val"])
    validate_split(splits["train"], splits["test"])
    for name, rows in splits.items():
        write_examples(rows, OUTPUT / f"{name}.jsonl")
    vocabulary.save(OUTPUT / "vocabulary.json")
    (OUTPUT / "data_audit.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    print(json.dumps({name: len(rows) for name, rows in splits.items()}, indent=2))

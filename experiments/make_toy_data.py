from pathlib import Path
from graphbind.toy import make_toy_dataset

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "toy"
MAX_FAMILIES = 50
RENDERINGS = 2
SEED = 17

if __name__ == "__main__":
    print(make_toy_dataset(OUTPUT, MAX_FAMILIES, RENDERINGS, SEED))

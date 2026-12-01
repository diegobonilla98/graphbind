from pathlib import Path
import json
from graphbind.image_data import atomic_json
from graphbind.vlm_comparison import diverse_regions


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/vlm_comparison_20261102"
CONFIG = ROOT / "configs/vlm_comparison.json"


def inventory():
    result=[]
    for folder in sorted(Path('/home/boni/.cache/huggingface/hub').glob('models--*')):
        for snapshot in (folder/'snapshots').glob('*'):
            path=snapshot/'config.json'
            if not path.exists():
                continue
            config=json.loads(path.read_text())
            if not config.get('vision_config'):
                continue
            index=snapshot/'model.safetensors.index.json'
            names=set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {p.name for p in snapshot.glob('*.safetensors')}
            complete=bool(names) and all((snapshot/name).exists() for name in names)
            result.append({'repo':folder.name.removeprefix('models--').replace('--','/'),'path':str(snapshot),
                'revision':snapshot.name,'architectures':config.get('architectures'),'complete':complete,
                'weight_bytes':sum((snapshot/n).stat().st_size for n in names if (snapshot/n).exists())})
    atomic_json(OUTPUT/'inventory.json',result)
    return result


if __name__ == '__main__':
    print(json.dumps(inventory(),indent=2))
    for path in sorted((OUTPUT/'discovery').glob('*.json')):
        row=json.loads(path.read_text())
        atomic_json(OUTPUT/'selection'/path.name,{'selected_regions':[r.model_dump() for r in diverse_regions(row)],
            'all_input_regions':len(row['regions']),'scope':'Fixed 32-region screening subset; no discovery records are discarded or rewritten'})

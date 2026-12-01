from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from experiments.preview_discovery import display_sample


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "runs/region_completion_20261102/reviewed"


def preview(path: Path, output_dir: Path | None = None):
    record = json.loads(path.read_text())
    annotation = record["annotation"]
    nodes = {n["id"]: n for n in annotation["nodes"]}
    anchors = [n for n in nodes.values() if n["id"].startswith("a_")]
    instance_ids={i['canonical_id'] for i in record.get('visual_review',{}).get('corrections',{}).get('instances',[])}
    names={n['id']:f"{n['label']} [{n['id'].removeprefix('a_')}]" for n in anchors}
    parts = {"head", "eye", "ear", "leg", "tail", "neck", "muzzle", "ossicones", "stem", "petal", "leaf", "handle"}
    selected=[n for n in anchors if n['id'] in instance_ids and .015<(n['box'][2]-n['box'][0])*(n['box'][3]-n['box'][1])<.8][:10]
    if len(selected)<2:
        additional=sorted([n for n in anchors if n not in selected and .02<(n['box'][2]-n['box'][0])*(n['box'][3]-n['box'][1])<.7],key=lambda n:len(n['region_ids']),reverse=True)
        selected+=additional[:4]
    selected += [n for n in anchors if n["label"] in parts and n not in selected][:8]
    with Image.open(record["image_path"]) as source:
        image = source.convert("RGB")
    fig = plt.figure(figsize=(18, 11), layout="constrained")
    grid = fig.add_gridspec(3, 6, height_ratios=[3, 1, 1])
    for col, title, overlay in [(0, "Original image", []), (2, "Selected corrected objects and parts", selected)]:
        axis = fig.add_subplot(grid[0, col:col + 2])
        axis.imshow(image)
        for i, n in enumerate(overlay):
            x1, y1, x2, y2 = n["box"]
            color = plt.get_cmap("tab20")(i % 20)
            axis.add_patch(Rectangle((x1 * image.width, y1 * image.height),
                (x2-x1) * image.width, (y2-y1) * image.height, fill=False, color=color, linewidth=1))
            axis.text(x1 * image.width, y1 * image.height, names[n['id']], fontsize=6,
                color="white", bbox={"facecolor": "black", "alpha": 0.7, "pad": 1, "edgecolor": "none"})
        axis.set_title(title)
        axis.axis("off")
    axis = fig.add_subplot(grid[0, 4:6])
    axis.axis("off")
    edges = [e for e in annotation["edges"] if e["source"].startswith("a_") and e["target"].startswith("a_")]
    edges.sort(key=lambda e:(not(e['source'] in instance_ids and e['target'] in instance_ids),e['predicate']=='part of',e['source'],e['target']))
    lines = ["Selected directed relations (subject → object)", ""]
    for edge in edges[:23]:
        lines.append(f'{names[edge["source"]]} — {edge["predicate"]} → {names[edge["target"]]}')
    axis.text(0, 0.95, "\n".join(lines), fontsize=8, va="top", linespacing=1.7)
    mapping = {r: n for n in nodes.values() for r in n["region_ids"]}
    sample = display_sample(record["regions"])
    for i, region in enumerate(sample):
        n = mapping[region["id"]]
        axis = fig.add_subplot(grid[1 + i//6, i%6])
        box = [v*d for v,d in zip(region["box"], [image.width, image.height]*2)]
        axis.imshow(image.crop(box))
        axis.axis("off")
        attrs = ", ".join(n["attributes"][:3])
        axis.set_title(f'{region["id"]}: {n["label"]}\n{attrs[:65]}', fontsize=9)
    fig.suptitle(f'{path.stem}: {len(record["regions"])} regions accounted for; '
        f'{len(nodes)} graph nodes; {len(annotation["edges"])} directed edges\n'
        'Luna-generated draft. Displays selected nodes/edges and a crop sample; full graph is in JSON.', fontsize=13)
    destination = (output_dir or DIRECTORY / "previews") / f"{path.stem}.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=140)
    plt.close(fig)
    text = [f'# Graph draft: {path.stem}', '', annotation['description'], '', '## Nodes', '']
    text.extend(f'- `{n["id"]}`: **{n["label"]}**; {", ".join(n["attributes"])}; regions: {", ".join(n["region_ids"])}' for n in nodes.values())
    text += ['', '## Directed relations', '']
    text.extend(f'- `{e["source"]}` → **{e["predicate"]}** → `{e["target"]}`' for e in annotation['edges'])
    destination.with_suffix('.md').write_text('\n'.join(text) + '\n')


if __name__ == "__main__":
    for path in sorted(DIRECTORY.glob("*.json")):
        if path.stem != "summary":
            preview(path)

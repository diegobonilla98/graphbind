from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "runs/discovery_20261102/parallel"
OUTPUT = ROOT / "runs/discovery_20261102/previews"


def draw_boxes(axis, image, regions, labels=False):
    axis.imshow(image)
    for i, region in enumerate(regions):
        x1, y1, x2, y2 = region["box"]
        color = plt.get_cmap("tab20")(i % 20) if labels else "#ffb000"
        axis.add_patch(Rectangle((x1 * image.width, y1 * image.height),
            (x2 - x1) * image.width, (y2 - y1) * image.height,
            fill=False, edgecolor=color, linewidth=1 if labels else 0.4, alpha=0.85 if labels else 0.16))
        if labels:
            axis.text(x1 * image.width, y1 * image.height, region["label"], fontsize=6,
                color="white", bbox={"facecolor": "black", "alpha": 0.65, "pad": 1, "edgecolor": "none"})
    axis.axis("off")


def display_sample(regions, limit=12):
    selected = []
    occupied = set()
    for region in regions:
        x1, y1, x2, y2 = region["box"]
        area = (x2 - x1) * (y2 - y1)
        size = 0 if area < 0.01 else 1 if area < 0.1 else 2
        key = (min(3, int((x1 + x2) * 2)), min(3, int((y1 + y2) * 2)), size)
        if key in occupied:
            continue
        occupied.add(key)
        selected.append(region)
        if len(selected) == limit:
            break
    return selected


def preview(record_path: Path, output: Path):
    row = json.loads(record_path.read_text())
    with Image.open(row["image_path"]) as source:
        image = source.convert("RGB")
    named = [r for r in row["regions"] if r["label"] != "unknow"]
    unidentified = [r for r in row["regions"] if r["label"] == "unknow"]
    fig = plt.figure(figsize=(16, 10), layout="constrained")
    grid = fig.add_gridspec(3, 6, height_ratios=[3, 1, 1])
    for column, title, regions, labels in [(0, "Original image", [], False),
            (2, f"Detector names: {len(named)} hypotheses", named, True),
            (4, f"All {len(unidentified)} retained unknow regions", unidentified, False)]:
        axis = fig.add_subplot(grid[0, column:column + 2])
        draw_boxes(axis, image, regions, labels)
        axis.set_title(title, fontsize=12)
    for index, region in enumerate(display_sample(unidentified)):
        axis = fig.add_subplot(grid[1 + index // 6, index % 6])
        box = [value * dimension for value, dimension in zip(region["box"], [image.width, image.height] * 2)]
        axis.imshow(image.crop(box))
        axis.axis("off")
        axis.set_title(f'{region["id"]}: unknow', fontsize=10)
    fig.suptitle(f'{record_path.stem}: {len(row["regions"])} merged candidates, all saved in JSON\n'
        'Bottom: spatial/size-diverse crop sample for display only. Names are unverified; no attributes or relations inferred.', fontsize=13)
    fig.savefig(output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path in sorted(RECORDS.glob("*.json")):
        preview(path, OUTPUT / f"{path.stem}.png")

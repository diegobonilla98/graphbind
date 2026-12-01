from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "runs/region_completion_20261102/reviewed/000000000025.json"
OUTPUT = RECORD.parent / "previews/giraffe_identity.png"


def preview():
    record = json.loads(RECORD.read_text())
    nodes = {n["id"]: n for n in record["annotation"]["nodes"]}
    instances = {i["canonical_id"]: i for i in record["visual_review"]["corrections"]["instances"]}
    ids = ["a_small_giraffe", "a_main_giraffe"]
    if any(i not in instances for i in ids):
        raise ValueError("The identity audit must preserve both giraffes before making this preview")
    with Image.open(record["image_path"]) as source:
        image = source.convert("RGB")
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
    axes[0].imshow(image)
    text = []
    for letter, canonical, color in zip(["A", "B"], ids, ["#28bfff", "#ff8c28"]):
        node = nodes[canonical]
        x1,y1,x2,y2 = node["box"]
        axes[0].add_patch(Rectangle((x1*image.width,y1*image.height),(x2-x1)*image.width,
            (y2-y1)*image.height,fill=False,color=color,linewidth=3))
        axes[0].text(x1*image.width,y1*image.height-6,f"Giraffe {letter}",color=color,fontsize=14,fontweight="bold",
            bbox={"facecolor":"black","alpha":0.8,"pad":2,"edgecolor":"none"})
        instance = instances[canonical]
        text += [f"Giraffe {letter}: {canonical}", "  " + ", ".join(node["attributes"]),
            f"  Whole-instance references: {len(instance['whole_node_ids'])}", "  Selected parts assigned to this individual:"]
        text += ["    " + part + " (" + nodes[part]["label"] + ")" for part in instance["part_node_ids"][:8]]
        text += [""]
    links = [e for e in record["graph"]["edges"] if e["source"] in ids and e["target"] in ids]
    text += ["Relations between these individuals:"]
    names = dict(zip(ids,["Giraffe A","Giraffe B"]))
    text += [names[e["source"]]+" — "+e["predicate"]+" → "+names[e["target"]] for e in links]
    axes[0].axis("off")
    axes[1].axis("off")
    axes[1].text(0,1,"\n".join(text),va="top",fontsize=10,linespacing=1.45)
    fig.suptitle("Separate physical instances, shared category label: giraffe",fontsize=16)
    fig.supxlabel("A/B identify instances in this preview; arbitrary ID strings do not enter the embedding. Luna-generated draft.",fontsize=10)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUTPUT,dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    preview()

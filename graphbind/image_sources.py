from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET
from .image_data import ImageSource, image_sha256, validate_image_splits
from .schema import Node


def legacy_graph_draft(path: Path) -> str:
    namespace = {"g": "http://www.gexf.net/1.2draft"}
    root = ET.parse(path).getroot()
    definitions = {a.attrib["id"]: a.attrib["title"] for a in root.findall('.//g:attributes[@class="node"]/g:attribute', namespace)}
    nodes = []
    for node in root.findall(".//g:node", namespace):
        attributes = {definitions[a.attrib["for"]]: a.attrib.get("value") for a in node.findall("g:attvalues/g:attvalue", namespace)}
        nodes.append({"id": node.attrib["id"], "type": attributes.get("type"), "description": attributes.get("desc")})
    edges = [{k: edge.attrib[k] for k in ["source", "target", "label"]} for edge in root.findall(".//g:edge", namespace)]
    return json.dumps({"nodes": nodes, "edges": edges})


def prepare_coco_sources(annotation_path: str | Path, images_root: str | Path, count=5000, seed=17,
                         legacy_root: str | Path | None = None, max_objects=32) -> list[ImageSource]:
    if count < 1 or max_objects < 2:
        raise ValueError("Positive source count and max_objects >= 2 are required")
    data = json.loads(Path(annotation_path).read_text())
    categories = {c["id"]: c["name"] for c in data["categories"]}
    annotations = defaultdict(list)
    for row in data["annotations"]:
        if not row.get("iscrowd", 0):
            annotations[row["image_id"]].append(row)
    strata = defaultdict(list)
    for image in data["images"]:
        objects = annotations[image["id"]]
        if not 2 <= len(objects) <= max_objects:
            continue
        classes = Counter(o["category_id"] for o in objects)
        key = (classes.most_common(1)[0][0], max(classes.values()) > 1, len(objects) // 5)
        strata[key].append(image)
    for members in strata.values():
        members.sort(key=lambda image: hashlib.sha256(f"{seed}:{image['id']}".encode()).hexdigest())
    selected = []
    while strata and len(selected) < count:
        for key in sorted(list(strata)):
            selected.append(strata[key].pop())
            if not strata[key]:
                del strata[key]
            if len(selected) == count:
                break
    sources = []
    for image in selected:
        path = (Path(images_root) / image["file_name"]).resolve()
        digest = image_sha256(path)
        bucket = int(hashlib.sha256(f"{seed}:{digest}".encode()).hexdigest()[:16], 16) / 2**64
        split = "train" if bucket < 0.8 else "val" if bucket < 0.9 else "test"
        proposals = []
        for obj in annotations[image["id"]]:
            x, y, width, height = obj["bbox"]
            box = (max(0, x / image["width"]), max(0, y / image["height"]),
                   min(1, (x + width) / image["width"]), min(1, (y + height) / image["height"]))
            if box[0] < box[2] and box[1] < box[3]:
                proposals.append(Node(id=f"coco{obj['id']}", label=categories[obj["category_id"]], box=box))
        legacy = None
        if legacy_root:
            legacy_path = Path(legacy_root) / f"{image['id']:012d}" / "graph.gexf"
            if legacy_path.exists():
                legacy = legacy_graph_draft(legacy_path)
        sources.append(ImageSource(id=f"coco-{image['id']:012d}", image_path=str(path), source_group=digest,
                                   split=split, proposals=proposals, legacy_draft=legacy))
    validate_image_splits(sources)
    return sources

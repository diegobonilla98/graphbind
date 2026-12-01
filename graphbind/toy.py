from pathlib import Path
import hashlib
import itertools
import random
from PIL import Image, ImageDraw
from .data import write_examples
from .schema import Edge, Example, NegativeCaption, Node, SceneGraph, Vocabulary


COLORS = {"red": (210, 45, 45), "blue": (40, 90, 220), "green": (40, 160, 80)}
SHAPES = ("circle", "square", "triangle")


def render_pair(path: Path, first, second, axis: str, seed: int):
    rng = random.Random(seed)
    size = 64
    image = Image.new("RGB", (size, size), (245, 245, 245))
    draw = ImageDraw.Draw(image)
    centers = [(0.25, 0.5), (0.75, 0.5)] if axis == "horizontal" else [(0.5, 0.25), (0.5, 0.75)]
    boxes = []
    for (color, shape), (cx, cy) in zip([first, second], centers):
        cx += rng.uniform(-0.025, 0.025)
        cy += rng.uniform(-0.025, 0.025)
        radius = rng.uniform(0.13, 0.16)
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        pixels = tuple(round(value * size) for value in box)
        if shape == "circle":
            draw.ellipse(pixels, fill=COLORS[color])
        elif shape == "square":
            draw.rectangle(pixels, fill=COLORS[color])
        else:
            x1, y1, x2, y2 = pixels
            draw.polygon([((x1 + x2) / 2, y1), (x1, y2), (x2, y2)], fill=COLORS[color])
        boxes.append(box)
    image.save(path)
    return boxes


def make_toy_dataset(root: str | Path, max_families: int = 50, renderings: int = 2, seed: int = 17) -> dict:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    concepts = list(itertools.product(COLORS, SHAPES))
    families = [(first, second, axis) for first, second in itertools.combinations(concepts, 2) for axis in ["horizontal", "vertical"]]
    random.Random(seed).shuffle(families)
    split_rows = {"train": [], "val": [], "test": []}
    for family_index, (first, second, axis) in enumerate(families[:max_families]):
        family = f"{first}-{second}-{axis}"
        family_hash = hashlib.sha256(family.encode()).hexdigest()
        bucket = int(family_hash[:8], 16) % 5
        split = "val" if bucket == 0 else "test" if bucket == 1 else "train"
        forward, inverse = ("left of", "right of") if axis == "horizontal" else ("above", "below")
        for direction in [0, 1]:
            a, b = (first, second) if direction == 0 else (second, first)
            group = f"toy-{family_hash[:12]}-{direction}"
            for rendering in range(renderings):
                image_id = f"{group}-{rendering}"
                relative_path = f"images/{image_id}.png"
                boxes = render_pair(root / relative_path, a, b, axis, seed + 1000 * family_index + 100 * direction + rendering)
                nodes = [Node(id="a", label=a[1], attributes=[a[0]], attributes_complete=True, box=boxes[0]),
                         Node(id="b", label=b[1], attributes=[b[0]], attributes_complete=True, box=boxes[1])]
                edges = [Edge(source="a", target="b", predicate=forward), Edge(source="b", target="a", predicate=inverse)]
                graph = SceneGraph(nodes=nodes, edges=edges, nodes_complete=True, edges_complete=True)
                text_graph = graph.model_copy(deep=True)
                for node in text_graph.nodes:
                    node.box = None
                negative_graph = text_graph.model_copy(deep=True)
                for edge in negative_graph.edges:
                    edge.source, edge.target = edge.target, edge.source
                caption = f"A {a[0]} {a[1]} is {forward} a {b[0]} {b[1]}."
                paraphrase = f"A {b[0]} {b[1]} is {inverse} a {a[0]} {a[1]}."
                negative = f"A {b[0]} {b[1]} is {forward} a {a[0]} {a[1]}."
                for variant, text in enumerate([caption, paraphrase]):
                    split_rows[split].append(Example(id=f"{image_id}-caption{variant}", image_path=relative_path, caption=text, group_id=group,
                        source_group=family_hash, image_graph=graph, text_graph=text_graph,
                        negatives=[NegativeCaption(text=negative, graph=negative_graph, verified=True)],
                        provenance={"source": "procedural_diagnostic_only", "composition_family": family, "split": split}))
    for split, rows in split_rows.items():
        if not rows:
            raise ValueError("Too few families to create all splits")
        write_examples(rows, root / f"{split}.jsonl")
    vocabulary = Vocabulary.from_examples(split_rows["train"])
    vocabulary.save(root / "vocabulary.json")
    return {split: len(rows) for split, rows in split_rows.items()}

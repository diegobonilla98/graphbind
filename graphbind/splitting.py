from collections import defaultdict
from pathlib import Path
import hashlib
from .schema import Example


def grouped_split(examples: list[Example], train_fraction=0.8, val_fraction=0.1, seed=17):
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 - train_fraction):
        raise ValueError("Invalid split proportions")
    parent = list(range(len(examples)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        parent[find(first)] = find(second)

    observed = {}
    image_hashes = {}
    for i, example in enumerate(examples):
        path = str(Path(example.image_path).resolve())
        if path not in image_hashes:
            image_hashes[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        keys = [("group", example.group_id), ("image", image_hashes[path])]
        if example.source_group is not None:
            keys.append(("source", example.source_group))
        for key in keys:
            if key in observed:
                union(i, observed[key])
            observed[key] = i
    components = defaultdict(list)
    for i, example in enumerate(examples):
        components[find(i)].append(example)
    result = {"train": [], "val": [], "test": []}
    for members in components.values():
        signature = f"{seed}:" + "|".join(sorted(e.id for e in members))
        value = int.from_bytes(hashlib.sha256(signature.encode()).digest()[:8], "big") / 2 ** 64
        split = "train" if value < train_fraction else "val" if value < train_fraction + val_fraction else "test"
        result[split].extend(members)
    if any(not rows for rows in result.values()):
        raise ValueError("Not enough independent groups for three nonempty splits. Increase the dataset or adjust fractions.")
    return result

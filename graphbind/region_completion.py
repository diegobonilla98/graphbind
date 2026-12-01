from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import math
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field
from .annotation_client import AwaitingBatch, StructuredImageTeacher
from .discovery import DiscoveredRegion
from .graph_completion import CompletedEdge, CompletedGraph, CompletedNode, completion_prompt, validate_coverage
from .image_data import atomic_json, image_sha256
from .schema import StrictModel
from .prompt_packing import compact_crop_prompt


class RegionLabel(StrictModel):
    id: str
    label: str = Field(min_length=1)
    attributes: list[str]
    alias_id: str | None


class RegionCompletion(StrictModel):
    regions: list[RegionLabel]
    edges: list[CompletedEdge]


class GraphProposal(StrictModel):
    nodes: list[CompletedNode]
    edges: list[CompletedEdge]
    description: str


def box_iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (first[2] - first[0]) * (first[3] - first[1])
    area2 = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (area1 + area2 - intersection)


def crop_sheet(image_path: str, regions: list[DiscoveredRegion], path: Path):
    with Image.open(image_path) as source:
        original = source.convert("RGB")
    canvas = Image.new("RGB", (1024, 1024), "#eeeeee")
    overview = original.copy()
    overview.thumbnail((1000, 480))
    canvas.paste(overview, ((1024 - overview.width) // 2, 18))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    draw.text((10, 0), "Original image above; numbered region crops below", fill="black", font=font)
    for i, region in enumerate(regions):
        x, y = (i % 8) * 128, 512 + (i // 8) * 128
        x1,y1,x2,y2 = region.box
        box = (math.floor(x1*original.width),math.floor(y1*original.height),
            min(original.width,math.ceil(x2*original.width)),min(original.height,math.ceil(y2*original.height)))
        crop = original.crop(box)
        factor = min(124 / crop.width, 102 / crop.height)
        crop = crop.resize((max(1, round(crop.width * factor)), max(1, round(crop.height * factor))), Image.Resampling.LANCZOS)
        canvas.paste(crop, (x + (128 - crop.width) // 2, y))
        draw.text((x + 3, y + 104), region.id, fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def validate_region_batch(result: RegionCompletion, regions: list[DiscoveredRegion], anchors: CompletedGraph):
    ids = [r.id for r in result.regions]
    expected = {r.id for r in regions}
    if len(ids) != len(expected) or set(ids) != expected:
        raise ValueError("Luna must return each crop/region ID exactly once")
    anchor_map = {n.id: n for n in anchors.nodes}
    source_map = {r.id: r for r in regions}
    for region in result.regions:
        CompletedNode(id=region.id, label=region.label, attributes=region.attributes,
            region_ids=[region.id], box=source_map[region.id].box)
        if region.alias_id is not None:
            if region.alias_id not in anchor_map:
                raise ValueError("Region alias points to missing canonical node")
            anchor = anchor_map[region.alias_id]
            if region.label != anchor.label or region.label == "unknow" or box_iou(source_map[region.id].box, anchor.box) < 0.6:
                raise ValueError("Alias must have identical category and IoU >= 0.6; parts and whole scenes cannot collapse")
    valid = expected | set(anchor_map)
    invalid = [e.model_dump() for e in result.edges if e.source not in valid or e.target not in valid or e.source == e.target]
    if invalid:
        raise ValueError(f"Invalid relation endpoints: {invalid[:8]}. Use exact IDs; permitted anchors: {sorted(anchor_map)}; current regions: {sorted(expected)}")


def assemble_graph(anchors: CompletedGraph, batches: list[RegionCompletion], regions: list[DiscoveredRegion]) -> CompletedGraph:
    nodes = {n.id: n.model_copy(deep=True) for n in anchors.nodes}
    source_map = {r.id: r for r in regions}
    aliases = {}
    for batch in batches:
        for region in batch.regions:
            if region.alias_id is not None:
                canonical = nodes[region.alias_id]
                canonical.region_ids.append(region.id)
                canonical.attributes = sorted(set(canonical.attributes + region.attributes))
                aliases[region.id] = canonical.id
            else:
                nodes[region.id] = CompletedNode(id=region.id, label=region.label, attributes=region.attributes,
                    region_ids=[region.id], box=source_map[region.id].box)
    edges = {(e.source, e.target, e.predicate) for e in anchors.edges}
    for batch in batches:
        for edge in batch.edges:
            source, target = aliases.get(edge.source, edge.source), aliases.get(edge.target, edge.target)
            if source != target:
                edges.add((source, target, edge.predicate))
    graph = CompletedGraph(nodes=list(nodes.values()), edges=[CompletedEdge(source=s, target=t, predicate=p)
        for s, t, p in sorted(edges)], description=anchors.description)
    validate_coverage(graph, regions)
    return graph


def constrain_aliases(result: RegionCompletion, regions: list[DiscoveredRegion], anchors: CompletedGraph):
    result = result.model_copy(deep=True)
    source_map = {r.id: r for r in regions}
    anchor_map = {n.id: n for n in anchors.nodes}
    rejected = []
    for region in result.regions:
        if region.alias_id is None or region.id not in source_map:
            continue
        anchor = anchor_map.get(region.alias_id)
        if anchor is None or region.label != anchor.label or region.label == "unknow" or box_iou(source_map[region.id].box, anchor.box) < 0.6:
            rejected.append({"region_id": region.id, "proposed_alias": region.alias_id,
                "reason": "category/geometry check failed; retained as a separate node"})
            region.alias_id = None
    return result, rejected


def complete_regions(record: dict, teacher: StructuredImageTeacher, output: Path, batch_size=32, workers=4,
                     label_teacher: StructuredImageTeacher | None = None, compact_context: bool=False) -> dict:
    if not 1 <= batch_size <= 32:
        raise ValueError("Crop sheets support 1-32 regions per request")
    if image_sha256(record["image_path"]) != record["image_sha256"]:
        raise ValueError("Discovery image bytes changed")
    regions = [DiscoveredRegion.model_validate(r) for r in record["regions"]]
    base = completion_prompt(record)
    payload = base[base.index('\n{"pipeline_version"'):]
    prompt = (
        "Inspect the original image and ALL fallible discovery proposals below. Build a detailed scene graph of "
        "distinct visible objects, individual instances, parts, surfaces and background. Correct detector label errors. "
        "Include visible colors, materials, texture, shape and pattern as short atomic attributes, not sentences. "
        "Use simple category labels and detailed directed positive relations. Separate parts such as eyes, ears, heads, "
        "legs, tails, branches, petals, leaves, stems and containers. Enumerate separable individual instances. "
        "Only enumerate parts actually visible in the pixels: do NOT fill an anatomical inventory of hidden eyes or legs. "
        "Do not infer age/sex from size or occlusion, or invent hidden interactions. Include no negative or uncertainty statuses. Unknown identity uses 'unknow'. "
        "No fixed ontology or node limit. Here you create canonical semantic ANCHORS; region assignment happens in a "
        "separate crop-labeling stage. EVERY node must have region_ids=[] in THIS response. "
        "Node IDs must start with 'a_'. Each edge must use exact existing node IDs; never substitute node labels for IDs. "
        "Box coordinates are tight xyxy normalized to the original image. "
        "PF-RPN scores can exceed 1; all detector labels and scores are fallible hints. "
        "'part of' goes part -> whole, 'in' content -> container, 'on' supported item -> support. "
        "No self edges. Multiple predicates per ordered pair are allowed. Return complete graph, not edits.\n" + payload)
    proposal, anchor_meta = teacher.generate(prompt, GraphProposal, record["image_path"])
    try:
        anchors = CompletedGraph.model_validate(proposal.model_dump())
    except ValueError as error:
        repair = prompt + "\nYour graph failed validation: " + str(error) + "\nReturn the corrected complete graph using exact existing endpoint IDs. Previous draft:\n" + proposal.model_dump_json()
        proposal, anchor_meta = teacher.generate(repair, GraphProposal, record["image_path"])
        anchors = CompletedGraph.model_validate(proposal.model_dump())
    if any(n.region_ids or not n.id.startswith("a_") for n in anchors.nodes):
        raise ValueError("Anchor nodes require empty region_ids and a_ IDs")
    identity = {"discovery_sha256": hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest(),
        "batch_size": batch_size, "anchor_cache_key": anchor_meta["cache_key"], "pipeline_version": 3,
        "label_model": (label_teacher or teacher).model.__dict__, "compact_context":compact_context}
    identity_path = output / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Saved crop batches belong to different discovery/anchors/settings; choose a fresh output directory")
    atomic_json(identity_path, identity)
    atomic_json(output / "anchors.json", {"annotation": anchors.model_dump(), "request": anchor_meta})
    chunks = [regions[i:i + batch_size] for i in range(0, len(regions), batch_size)]
    label_teacher = label_teacher or teacher

    def label_chunk(index):
        chunk = chunks[index]
        saved = output / "batches" / f"{index:03d}.json"
        if saved.exists():
            saved_record = json.loads(saved.read_text())
            result = RegionCompletion.model_validate(saved_record["annotation"])
            validate_region_batch(result, chunk, anchors)
            return result
        sheet = output / "crops" / f"{index:03d}.png"
        crop_sheet(record["image_path"], chunk, sheet)
        proposals = [{**r.model_dump(), "eligible_alias_ids": [n.id for n in anchors.nodes if box_iou(r.box,n.box) >= 0.6]} for r in chunk]
        prompt = (
            "The attached image contains the original scene at the top and numbered REGION CROPS below. "
            "Label EVERY listed crop ID exactly once using what that crop actually shows, with its original scene context. "
            "These are overlapping multiscale proposals: a head is not a whole animal, a leg is not a head, a background "
            "crop is not an animal. Correct confident detector mistakes. Retain unresolved identity as literal 'unknow'. "
            "Use short simple category labels; attributes are atomic visible properties such as brown, spotted, striped, "
            "ceramic, glossy, rounded. Include broad mixed regions if needed, never drop a crop. "
            "alias_id is normally null. Set it to a canonical ANCHOR ID ONLY when the crop refers to EXACTLY the same "
            "physical entity, label EXACTLY matches that anchor's category, and box IoU with that anchor is >=0.6. "
            "The precomputed eligible_alias_ids list contains ALL geometrically permitted anchors; alias_id must come from it or be null. "
            "Otherwise use null and retain a separate node. A part cannot alias its whole. If in doubt keep separate. "
            "Add useful visibly true directed edges FROM current crop IDs TO canonical anchors or other current crop IDs: "
            "part -> whole for 'part of', content -> container for 'in', entity -> support for 'on'. "
            "Several predicates per ordered pair allowed. No self relations, no absent/uncertain status, no negative labels. "
            "Only name actually visible parts, not expected hidden anatomy. Do not infer age/sex from size or occlusion. "
            "Do not infer eating just from a lowered head. Node IDs and region IDs are not interchangeable with labels. "
            "Full image coordinates are normalized xyxy; original image dimensions: " + str(record["image_size"])
            + ". Native PF scores are not probabilities and can exceed 1.\nCanonical anchors:\n"
            + anchors.model_dump_json() + "\nCurrent numbered regions and all detector provenance:\n"
            + json.dumps(proposals, separators=(",", ":")))
        if compact_context:
            prompt=compact_crop_prompt(prompt)
        result, metadata = label_teacher.generate(prompt, RegionCompletion, sheet)
        result, rejected = constrain_aliases(result, chunk, anchors)
        try:
            validate_region_batch(result, chunk, anchors)
        except ValueError as error:
            repair = prompt + "\nYour previous response failed validation: " + str(error) + (
                "\nCorrect the full response. Keep exactly one label entry for EACH listed region ID. "
                "Use alias_id=null when a proposed alias fails geometry/category checks. Previous response:\n") + result.model_dump_json()
            result, metadata = label_teacher.generate(repair, RegionCompletion, sheet)
            result, rejected = constrain_aliases(result, chunk, anchors)
            validate_region_batch(result, chunk, anchors)
        atomic_json(saved, {"annotation": result.model_dump(), "request": metadata, "rejected_aliases": rejected})
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(label_chunk,index) for index in range(len(chunks))]
        batches=[];waiting=[]
        for future in futures:
            try:batches.append(future.result())
            except AwaitingBatch as error:waiting.append(str(error))
        if waiting:raise AwaitingBatch(f'{len(waiting)} crop requests awaiting Batch results')
    graph = assemble_graph(anchors, batches, regions)
    return {"image_path": record["image_path"], "image_sha256": record["image_sha256"],
        "annotation": graph.model_dump(), "graph": graph.symbols_only(), "regions": record["regions"],
        "provenance": {"pipeline_version": 3, "review_status": "unreviewed_by_human", "region_coverage": len(regions),
            "anchor_request": anchor_meta, "batch_size": batch_size,
            "discovery_sha256": hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()}}

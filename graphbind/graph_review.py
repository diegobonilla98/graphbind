from .annotation_client import StructuredImageTeacher
from .discovery import DiscoveredRegion
from .graph_completion import CompletedEdge, CompletedGraph, CompletedNode, validate_coverage
from .image_data import image_sha256
from .schema import StrictModel


class NodeCorrection(StrictModel):
    id: str
    label: str
    attributes: list[str]


class InstanceIdentity(StrictModel):
    canonical_id: str
    whole_node_ids: list[str]
    part_node_ids: list[str]
    distinguishing_attributes: list[str]


class GraphCorrections(StrictModel):
    node_updates: list[NodeCorrection]
    remove_edges: list[CompletedEdge]
    add_edges: list[CompletedEdge]
    findings: list[str]
    instances: list[InstanceIdentity] = []


class FocusedCorrections(StrictModel):
    node_updates: list[NodeCorrection]
    findings: list[str]


def review_animal_age_claims(record: dict, teacher: StructuredImageTeacher) -> dict:
    graph = CompletedGraph.model_validate(record["annotation"])
    age_terms = {"adult", "juvenile", "young", "baby"}
    flagged = [n for n in graph.nodes if any(a.strip().lower() in age_terms for a in n.attributes)]
    if not flagged:
        return record
    prompt = (
        "Focused annotation correction on this original image: the following overlapping animal/part region nodes "
        "have age attributes that were inferred without sufficient visual evidence. Apparent image size and occlusion "
        "do not establish age. Correct EVERY listed node exactly once, retaining its ID/category and only supported "
        "visible properties. Remove adult/juvenile/young/baby age claims; do not replace them with a new inferred age. "
        "Return full corrected attribute lists, no deletion of nodes. Node boxes are normalized xyxy.\n"
        + "\n".join(n.model_dump_json() for n in flagged))
    corrections, metadata = teacher.generate(prompt, FocusedCorrections, record["image_path"])
    if {n.id for n in corrections.node_updates} != {n.id for n in flagged}:
        raise ValueError("Focused review must update exactly the flagged node IDs")
    edits = GraphCorrections(node_updates=corrections.node_updates, remove_edges=[], add_edges=[], findings=corrections.findings)
    result = apply_corrections(graph, edits)
    if any(a.strip().lower() in age_terms for n in result.nodes for a in n.attributes):
        raise ValueError("Unsupported age claims remain after focused correction")
    return {**record, "annotation": result.model_dump(), "graph": result.symbols_only(),
        "focused_attribute_review": {"corrections": corrections.model_dump(), "request": metadata}}


def apply_corrections(graph: CompletedGraph, corrections: GraphCorrections) -> CompletedGraph:
    result = graph.model_copy(deep=True)
    nodes = {n.id: n for n in result.nodes}
    updated = set()
    for update in corrections.node_updates:
        if update.id not in nodes or update.id in updated:
            raise ValueError("Correction refers to a missing or repeated node ID")
        updated.add(update.id)
        node = nodes[update.id]
        validated = CompletedNode(id=node.id, label=update.label, attributes=update.attributes,
            region_ids=node.region_ids, box=node.box)
        node.label, node.attributes = validated.label, validated.attributes
    edges = {(e.source, e.target, e.predicate) for e in result.edges}
    removed = {(e.source, e.target, e.predicate) for e in corrections.remove_edges}
    if removed - edges:
        raise ValueError(f"Cannot remove an edge that does not exist: {sorted(removed - edges)[:10]}")
    edges -= removed
    edges.update((e.source, e.target, e.predicate) for e in corrections.add_edges)
    whole_owners, part_owners, canonical_ids = {}, {}, set()
    for instance in corrections.instances:
        canonical = instance.canonical_id
        if canonical not in nodes or canonical in canonical_ids or canonical not in instance.whole_node_ids:
            raise ValueError("Each physical instance needs one distinct existing canonical node included in its whole-node IDs")
        canonical_ids.add(canonical)
        if set(instance.whole_node_ids) & set(instance.part_node_ids):
            raise ValueError("A node cannot be both whole-instance alias and part")
        for node_id in instance.whole_node_ids:
            if node_id not in nodes or node_id in whole_owners:
                raise ValueError("Instance membership references a missing node or assigns a node to more than one identity")
            whole_owners[node_id] = canonical
        for node_id in instance.part_node_ids:
            if node_id not in nodes:
                raise ValueError("Instance membership references a missing part node")
            part_owners.setdefault(node_id, set()).add(canonical)
        for node_id in instance.whole_node_ids + instance.part_node_ids:
            if node_id != canonical:
                predicate = "same instance as" if node_id in instance.whole_node_ids else "part of"
                edges.add((node_id, canonical, predicate))
    def ancestor(first, second):
        pending, visited = [first], set()
        while pending:
            current = pending.pop()
            if current == second:
                return True
            if current in visited:
                continue
            visited.add(current)
            pending.extend(t for s,t,p in edges if s == current and p in {"part of", "in"})
            pending.extend(s for s,t,p in edges if t == current and p == "contains")
        return False
    for parents in part_owners.values():
        for first in parents:
            for second in parents:
                if first != second and not ancestor(first, second) and not ancestor(second, first):
                    raise ValueError("Part assigned to more than one identity without a nested part-whole relationship")
    result.edges = [CompletedEdge(source=s, target=t, predicate=p) for s,t,p in sorted(edges)]
    return CompletedGraph.model_validate(result.model_dump())


def review_graph(record: dict, teacher: StructuredImageTeacher) -> dict:
    if image_sha256(record["image_path"]) != record["image_sha256"]:
        raise ValueError("Image bytes changed before graph review")
    graph = CompletedGraph.model_validate(record["annotation"])
    prompt = (
        "Review the attached original image and this detailed graph with normalized xyxy boxes. "
        "INSTANCE IDENTITY IS CRITICAL: different physical objects sharing a category remain distinct nodes. "
        "For example two people, animals, containers or vehicles with the same category label are different individuals. "
        "Never transfer the neck/head/eyes/legs/tail, color, or actions from one animal to the other. "
        "Never merge animals or containers because category labels match. Preserve their existing unique IDs. "
        "Include an instances inventory for the main repeated-category entities: exact canonical node ID, "
        "whole_node_ids (include canonical, plus only clear duplicate views of THAT SAME individual), "
        "part_node_ids (only clearly assigned parts of THAT individual), and visible distinguishing attributes. "
        "No node may belong to two different individuals. Mixed scene regions do not belong to one animal. "
        "You need not list every multiscale crop in this inventory; prioritize canonical anchors and clear parts. "
        "Distinguishing attributes must describe visible evidence, not arbitrary IDs or invented colors. "
        "Add explicit left of/right of, above/below, or other visible relations BETWEEN the separate physical instances "
        "using their exact canonical IDs when supported. If the left individual and right individual swap roles, "
        "edge endpoints must change; renaming IDs alone does not change scene meaning. "
        "Audit existing part-of edges for assignments to the wrong individual and correct via remove_edges/add_edges. "
        "Correct unsupported or inaccurate object labels, attributes and directed relations. "
        "Inspect all nodes, not just anchors. This graph has overlapping multiscale region nodes; retain every node ID. "
        "Return targeted edits, not a replacement graph. Labels and attributes can change but nodes/regions cannot disappear. "
        "Do not infer age (juvenile/adult), sex, species-specific subspecies, posture, hidden anatomy or activity just "
        "from apparent image size, perspective, or occlusion. Replace unsupported age attributes with visible size/shape "
        "only when supported. A partly hidden animal is not necessarily young or lying down. "
        "Check every proposed body part against visible pixels; expected anatomy is not evidence of a visible part. "
        "Do not infer eating just from head position. Check colors, patterns and materials against the actual image. "
        "Make attributes short atomic visual properties, not category names or full descriptive sentences. "
        "For ambiguous fine identity use a supported broader category; retain literal 'unknow' if identification fails. "
        "Only positive edges belong in the graph. Remove an unsupported asserted edge without turning it into a negative label. "
        "Check part -> whole, content -> container, supported item -> support directions. "
        "Each update must give the full corrected label and attribute list for the exact ID. Never change the ID. "
        "Use only existing IDs in relations and list only existing triples in remove_edges. "
        "Findings should candidly describe remaining quality issues. This is not a human approval step.\nGraph:\n"
        + graph.model_dump_json())
    corrections, metadata = teacher.generate(prompt, GraphCorrections, record["image_path"])
    try:
        reviewed = apply_corrections(graph, corrections)
    except ValueError as error:
        repair = prompt + "\nYour edits failed validation: " + str(error) + (
            "\nReturn corrected edits using exact existing IDs and existing edges. "
            "Different sibling individuals cannot share whole-instance aliases or parts. "
            "A flower can be part of a bouquet while also being its own physical instance. Previous edits:\n") + corrections.model_dump_json()
        corrections, metadata = teacher.generate(repair, GraphCorrections, record["image_path"])
        reviewed = apply_corrections(graph, corrections)
    regions = [DiscoveredRegion.model_validate(r) for r in record["regions"]]
    validate_coverage(reviewed, regions)
    return {**record, "annotation": reviewed.model_dump(), "graph": reviewed.symbols_only(),
        "pre_review_annotation": graph.model_dump(), "visual_review": {"corrections": corrections.model_dump(), "request": metadata}}

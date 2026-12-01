from __future__ import annotations
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import random
from .annotation_client import StructuredImageTeacher, exclusive_file
from .image_data import ImageGraphExample, ImageSource, atomic_json, image_sha256, validate_image_graph, validate_image_splits, write_image_rows
from .schema import Edge, SceneGraph, Vocabulary
from .teacher import GRAPH_RULES, GraphAnnotation, TeacherBudgetExceeded, Verification


PIPELINE_VERSION = 3

PREDICATE_DEFINITIONS = {
    "in": "SOURCE is inside TARGET. The container is TARGET, never SOURCE.",
    "contains": "SOURCE is the container and TARGET is its contents. Food in a tray means tray contains food, never food contains tray.",
    "on": "SOURCE is supported by or resting on the surface of TARGET.",
    "under": "SOURCE is vertically below TARGET, not the reverse.",
    "above": "SOURCE is vertically above TARGET in the image.",
    "below": "SOURCE is vertically below TARGET in the image.",
    "left of": "SOURCE appears to the viewer's left of TARGET.",
    "right of": "SOURCE appears to the viewer's right of TARGET.",
    "in front of": "SOURCE is closer to the viewer than TARGET; depth must be visibly supported.",
    "behind": "SOURCE is farther from the viewer than TARGET; depth must be visibly supported.",
    "part of": "SOURCE is a constituent part of TARGET, not the whole containing its part.",
    "holding": "SOURCE is visibly holding TARGET; mere proximity is insufficient.",
    "eating": "SOURCE is visibly consuming TARGET; head position alone is insufficient.",
}

ASYMMETRIC_PREDICATES = {"in", "contains", "above", "below", "left of", "right of", "in front of", "behind", "part of"}

VISUAL_FIDELITY_RULES = (
    "A definite node label or attribute must be supported by what is visible: an uncertainty note does not "
    "make an unsupported definite label acceptable. Prefer a supported broader ontology label when exact "
    "identity is ambiguous; otherwise omit the fact and explain the limitation. "
    "Do not infer sitting, lying, standing, walking, or running from an occluded body or hidden legs. "
    "A lowered head alone does not establish eating, drinking, or another interaction. Use an uncertain "
    "edge when the action is ambiguous. Only assert attributes that the visible instance supports. "
    "Each node is one visually separable physical instance. Do not represent a color-based cluster of "
    "flowers, nuts, or fruit pieces as one individual flower, nut, or fruit. Enumerate clearly separable "
    "instances, and leave unresolved additional instances unannotated with nodes_complete=false. "
    "Do not fill the slot budget. Boxes must tightly bound the visible instance, not a nearby cluster, "
    "and must not invent an occluded full-body extent. Keep unresolved scene structure in uncertainty notes. "
    "When a grounding proposal matches a visible instance, reuse its ID and box unless visibly incorrect. "
    "Never merge distinct same-category proposals solely because they share a label. "
    "Prefer directly observable spatial facts when a functional interaction is not established. "
    "Occluded contact or hidden stems do not establish that an interaction or containment is absent: "
    "use uncertain rather than absent whenever the relevant evidence is hidden. "
)


def validate_relation_consistency(graph: SceneGraph, vocabulary: Vocabulary):
    present = {(e.source, e.target, e.predicate) for e in graph.edges if e.status == "present"}
    for source, target, predicate in present:
        if predicate in ASYMMETRIC_PREDICATES and (target, source, predicate) in present:
            raise ValueError(f"Contradictory directed claims: both {source} and {target} {predicate} each other; annotation rejected")
    for first, second in vocabulary.inverse_pairs:
        for source, target, predicate in present:
            if predicate == first and (source, target, second) in present:
                raise ValueError(f"Contradictory inverse predicates for {source}->{target}: {first}, {second}; annotation rejected")


def ontology_schema(vocabulary: Vocabulary) -> dict:
    schema = GraphAnnotation.model_json_schema()
    node = schema["$defs"]["Node"]["properties"]
    node["label"]["enum"] = list(vocabulary.objects[2:])
    for key in ["attributes", "absent_attributes"]:
        node[key]["items"]["enum"] = list(vocabulary.attributes)
    schema["$defs"]["Edge"]["properties"]["predicate"]["enum"] = list(vocabulary.predicates)
    return schema


def audit_image_edges(teacher: StructuredImageTeacher, path: str, graph: SceneGraph, chunk_size=32):
    triples = {(e.source, e.target, e.predicate) for e in graph.edges}
    triples.update((e.target, e.source, e.predicate) for e in graph.edges if e.status == "present")
    triples = sorted(triples)
    seed = int(image_sha256(path)[:16], 16)
    random.Random(seed).shuffle(triples)
    edges, records = [], []
    labels = {n.id: n.label for n in graph.nodes}
    for start in range(0, len(triples), chunk_size):
        chunk = triples[start:start + chunk_size]
        candidates = [{"index": i, "source": s, "target": t, "predicate": p,
                       "statement": f"{labels[s]} [{s}] {p} {labels[t]} [{t}]",
                       "predicate_definition": PREDICATE_DEFINITIONS.get(p, "Read the source as subject and target as object.")}
                      for i, (s, t, p) in enumerate(chunk)]
        prompt = VISUAL_FIDELITY_RULES + "Inspect each relation against the image and these exact grounded instances. Return every index exactly once. Entailed means visibly true; contradicted means visibly false, not merely unmentioned. Use uncertain whenever roles, occlusion, or grounding are ambiguous. Node attributes and the draft graph are claims to check, not independent evidence. No candidate is presumed true. A reversal can also be true.\nNodes: " + json.dumps([n.model_dump() for n in graph.nodes]) + "\nCandidates: " + json.dumps(candidates)
        result, metadata = teacher.generate(prompt, Verification, path)
        if sorted(v.index for v in result.verdicts) != list(range(len(chunk))):
            raise ValueError("Edge audit must return each candidate exactly once")
        verdicts = {v.index: v for v in result.verdicts}
        mapping = {"entailed": "present", "contradicted": "absent", "uncertain": "uncertain"}
        edges.extend(Edge(source=s, target=t, predicate=p, status=mapping[verdicts[i].status]) for i, (s, t, p) in enumerate(chunk))
        records.append({"request": metadata, "candidates": candidates, "verdicts": result.model_dump()})
    return graph.model_copy(update={"edges": edges, "edges_complete": False}), records


def annotate_image(source: ImageSource, generator: StructuredImageTeacher, reviewer: StructuredImageTeacher,
                   vocabulary: Vocabulary, max_nodes: int = 32) -> ImageGraphExample:
    ontology = {"objects": list(vocabulary.objects[2:]), "attributes": list(vocabulary.attributes), "predicates": list(vocabulary.predicates)}
    rules = (GRAPH_RULES + " " + VISUAL_FIDELITY_RULES + f" Use at most {max_nodes} nodes and ONLY the supplied ontology. "
             "Put properties such as red in attributes, never in object labels. Separate every individual instance. "
             "Do not force an edge between every pair. Keep all completeness flags false. "
             "Report unsupported or unrepresentable details in uncertain_details. Boxes are normalized xyxy. "
             "Object proposals and legacy descriptions are fallible hints, never evidence. Verify them visually.")
    definitions = "\nPredicate meanings: " + json.dumps({p: d for p, d in PREDICATE_DEFINITIONS.items() if p in vocabulary.predicates})
    prompt = rules + "\nOntology: " + json.dumps(ontology) + definitions + "\nGrounding proposals: " + json.dumps([n.model_dump() for n in source.proposals])
    if source.legacy_draft:
        prompt += "\nUntrusted legacy draft, for visual correction only: " + source.legacy_draft
    first, generation = generator.generate(prompt, GraphAnnotation, source.image_path, json_schema=ontology_schema(vocabulary))
    validate_image_graph(first.graph, vocabulary, max_nodes)
    audit_prompt = rules + "\nOntology: " + json.dumps(ontology) + definitions + "\nAudit and correct this draft against the image. Check missed and duplicate instances, agent/patient directions, attribute assignment, and hallucinated interactions. Do not trust the draft.\nDraft: " + first.graph.model_dump_json()
    if source.proposals:
        audit_prompt += "\nGrounding proposals, to verify visually: " + json.dumps([n.model_dump() for n in source.proposals])
    reviewed, review = reviewer.generate(audit_prompt, GraphAnnotation, source.image_path, json_schema=ontology_schema(vocabulary))
    validate_image_graph(reviewed.graph, vocabulary, max_nodes)
    if not reviewed.graph.nodes:
        raise ValueError("Empty visual graph rejected for this object-scene dataset")
    graph, edge_audit = audit_image_edges(reviewer, source.image_path, reviewed.graph)
    graph.nodes_complete, graph.edges_complete = False, False
    for node in graph.nodes:
        node.attributes_complete = False
    validate_image_graph(graph, vocabulary, max_nodes)
    validate_relation_consistency(graph, vocabulary)
    return ImageGraphExample(id=source.id, image_path=source.image_path, source_group=source.source_group,
        split=source.split, graph=graph, provenance={"image_sha256": image_sha256(source.image_path),
            "pipeline_version": PIPELINE_VERSION, "ontology_hash": vocabulary.fingerprint(),
            "generation": generation, "review": review, "edge_audit": edge_audit,
            "initial_graph": first.graph.model_dump(), "evidence": reviewed.evidence,
            "uncertain_details": reviewed.uncertain_details, "annotation_status": "model_generated_not_human_ground_truth"})


def annotate_images(sources: list[ImageSource], generator: StructuredImageTeacher, reviewer: StructuredImageTeacher,
                    vocabulary: Vocabulary, output_dir: str | Path, workers: int = 4, max_nodes: int = 32) -> dict:
    if workers < 1 or max_nodes < 1 or len({s.id for s in sources}) != len(sources):
        raise ValueError("Positive workers/max_nodes and unique source IDs are required")
    validate_image_splits(sources)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    shards = root / "shards"
    shards.mkdir(exist_ok=True)
    planned = []
    for source in sources:
        signature = {"source": source.model_dump(), "image_sha256": image_sha256(source.image_path),
                     "generator": asdict(generator.model), "reviewer": asdict(reviewer.model),
                     "ontology": vocabulary.fingerprint(), "max_nodes": max_nodes, "version": PIPELINE_VERSION,
                     "generator_output_tokens": generator.max_output_tokens, "reviewer_output_tokens": reviewer.max_output_tokens}
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        planned.append((source, shards / f"{key}.json"))

    def process(item):
        source, destination = item
        with exclusive_file(destination.with_suffix(".lock")):
            if not destination.exists():
                row = annotate_image(source, generator, reviewer, vocabulary, max_nodes)
                atomic_json(destination, row.model_dump())
        return source.id

    errors = []
    with exclusive_file(root / "coordinator.lock"):
        pending = iter(item for item in planned if not item[1].exists())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            running = {}
            exhausted_budget = False
            for _ in range(workers):
                item = next(pending, None)
                if item:
                    running[pool.submit(process, item)] = item[0].id
            while running:
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    id_ = running.pop(future)
                    try:
                        future.result()
                        print(json.dumps({"id": id_, "status": "annotated", "budget": generator.ledger.summary()}), flush=True)
                    except Exception as error:
                        errors.append({"id": id_, "error_type": type(error).__name__, "error": str(error)[:1000]})
                        exhausted_budget |= isinstance(error, TeacherBudgetExceeded)
                    item = None if exhausted_budget else next(pending, None)
                    if item:
                        running[pool.submit(process, item)] = item[0].id
        rows = [ImageGraphExample.model_validate_json(p.read_text()) for _, p in planned if p.exists()]
        for split in ["train", "val", "test"]:
            write_image_rows(root / f"{split}.jsonl", [r for r in rows if r.split == split and r.review_status != "rejected"])
        summary = {"sources": len(sources), "completed": len(rows), "errors": errors,
                   "budget": generator.ledger.summary(), "human_approved": sum(r.review_status == "approved" for r in rows)}
        atomic_json(root / "summary.json", summary)
    return summary

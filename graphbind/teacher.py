from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import base64
import hashlib
import json
import mimetypes
import os
import random
import time
from typing import Literal
import requests
from pydantic import Field
from .schema import Edge, Example, NegativeCaption, SceneGraph, StrictModel


class GraphAnnotation(StrictModel):
    graph: SceneGraph
    evidence: list[str] = Field(default_factory=list)
    uncertain_details: list[str] = Field(default_factory=list)


class CaptionCandidate(StrictModel):
    text: str
    graph: SceneGraph
    kind: Literal["paraphrase", "counterfactual"]
    edit_type: str


class TextAnnotation(StrictModel):
    graph: SceneGraph
    candidates: list[CaptionCandidate]


class Verdict(StrictModel):
    index: int
    status: Literal["entailed", "contradicted", "uncertain"]
    evidence: str


class Verification(StrictModel):
    verdicts: list[Verdict]


class TeacherBudgetExceeded(RuntimeError):
    pass


class GeminiTeacher:
    def __init__(self, model: str = "gemini-3.8-flash", cache_dir: str | Path = ".cache/teacher", max_calls: int = 100, api_key: str | None = None,
                 timeout: float = 180, retries: int = 2, session=None):
        self.model = model
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.max_calls = max_calls
        self.timeout, self.retries = timeout, retries
        self.key = api_key or os.environ.get("GEMINI_API_KEY")
        self.session = session or requests.Session()
        self.ledger = self.cache / "requests.jsonl"
        self.calls = len(self.ledger.read_text().splitlines()) if self.ledger.exists() else 0

    def generate(self, prompt: str, schema: type[StrictModel], image_path: str | Path | None = None):
        parts = [{"text": prompt}]
        if image_path is not None:
            path = Path(image_path)
            mime = mimetypes.guess_type(path.name)[0]
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                raise ValueError("Teacher image inputs must be JPEG, PNG, or WebP")
            parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(path.read_bytes()).decode()}})
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 16384, "responseMimeType": "application/json", "responseJsonSchema": schema.model_json_schema()},
        }
        cache_key = hashlib.sha256(json.dumps({"model": self.model, "payload": payload}, sort_keys=True).encode()).hexdigest()
        destination = self.cache / f"{cache_key}.json"
        if destination.exists():
            saved = json.loads(destination.read_text(encoding="utf-8"))
            return schema.model_validate(saved["parsed"]), {"cache_key": cache_key, "cache_hit": True, "model_version": saved.get("model_version")}
        if not self.key:
            raise RuntimeError("Set GEMINI_API_KEY before paid annotation. Offline cache hits do not need a key.")
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        for attempt in range(self.retries + 1):
            if self.calls >= self.max_calls:
                raise TeacherBudgetExceeded("Persistent teacher request budget reached; retries count toward the limit")
            self.calls += 1
            with self.ledger.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"call": self.calls, "cache_key": cache_key, "attempt": attempt, "model": self.model, "timestamp": datetime.now(timezone.utc).isoformat()}) + "\n")
            try:
                response = self.session.post(endpoint, headers={"x-goog-api-key": self.key, "Content-Type": "application/json"}, json=payload, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError):
                if attempt == self.retries:
                    raise
                time.sleep(min(30, 2 ** attempt + random.random()))
                continue
            if response.status_code in {429, 500, 502, 503, 504} and attempt < self.retries:
                time.sleep(min(30, 2 ** attempt + random.random()))
                continue
            response.raise_for_status()
            raw = response.json()
            candidates = raw.get("candidates", [])
            if not candidates or candidates[0].get("finishReason") != "STOP":
                raise RuntimeError("Teacher output was blocked, incomplete, or empty; nothing is accepted")
            text = "".join(part.get("text", "") for part in candidates[0].get("content", {}).get("parts", []) if not part.get("thought", False))
            parsed = schema.model_validate_json(text)
            saved = {"parsed": parsed.model_dump(), "usage": raw.get("usageMetadata", {}), "model_version": raw.get("modelVersion", self.model), "raw": raw}
            temporary = destination.with_suffix(".tmp")
            temporary.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            os.replace(temporary, destination)
            return parsed, {"cache_key": cache_key, "cache_hit": False, "model_version": saved["model_version"], "usage": saved["usage"]}
        raise RuntimeError("Teacher retries exhausted")


GRAPH_RULES = """Use short, human-readable canonical English labels and directed subject-predicate-object edges. Use normalized xyxy boxes only for visually grounded image objects. Keep all useful spatial, action, possession and part-whole relations, with multiple predicates per pair when appropriate. Normalize active and passive voice to the same semantic role assignment. A node is an individual object instance, not an object class. Never use IDs, hashes, filenames, arbitrary numbers, whole captions or irrelevant attributes as semantic labels. Do not treat missing annotations as negatives. Explicitly mark an edge absent only when visual or textual evidence contradicts that predicate, and uncertain when ambiguous. Do not claim nodes_complete, edges_complete or attributes_complete unless every relevant item was checked under a specified finite vocabulary. Never infer that a plausible interaction is visible. Avoid unobservable intentions and unsupported facts. The bounded schema cannot encode negation scope, quantifier scope or events with more than two roles; flag these in uncertainty notes rather than inventing a representation."""



def review_edges(teacher: GeminiTeacher, image_path: Path, graph: SceneGraph, limit: int = 64):
    proposed = {}
    for edge in graph.edges:
        proposed[(edge.source, edge.target, edge.predicate)] = None
    for edge in graph.edges:
        if edge.status == "present":
            proposed[(edge.target, edge.source, edge.predicate)] = None
    triples = list(proposed)[:limit]
    if not triples:
        return graph, None
    prompt = "Independently inspect each candidate relation against the image. Object IDs refer to the supplied grounded instances. Entailed means visibly present; contradicted means visibly absent or false for these exact instances; use uncertain for occlusion or ambiguous roles. Do not assume the original relation or its reversal is true. Return every candidate index exactly once.\nNodes: " + json.dumps([node.model_dump() for node in graph.nodes]) + "\nCandidates: " + json.dumps([{"index": i, "source": s, "target": t, "predicate": p} for i, (s, t, p) in enumerate(triples)])
    checked, metadata = teacher.generate(prompt, Verification, image_path)
    if sorted(v.index for v in checked.verdicts) != list(range(len(triples))):
        raise ValueError("Edge verifier must return every candidate exactly once")
    verdicts = {v.index: v for v in checked.verdicts}
    edges = []
    status_map = {"entailed": "present", "contradicted": "absent", "uncertain": "uncertain"}
    for i, (source, target, predicate) in enumerate(triples):
        edges.append(Edge(source=source, target=target, predicate=predicate, status=status_map[verdicts[i].status]))
    reviewed = graph.model_copy(deep=True)
    reviewed.edges = edges
    reviewed.edges_complete = False
    return reviewed, {"request": metadata, "verdicts": checked.model_dump(), "candidate_limit": limit}

def annotate_example(teacher: GeminiTeacher, image_path: str | Path, caption: str, example_id: str, source_group: str | None = None,
                     max_nodes: int = 24, audit_visual_graph: bool = True, audit_edge_candidates: bool = True) -> list[Example]:
    image_path = Path(image_path).resolve()
    image_digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    image_prompt = f"Inspect only the image and construct its scene graph. {GRAPH_RULES} Use at most {max_nodes} nodes. If more relevant instances exist, retain the most salient and set nodes_complete=false. Give concise evidence and uncertainty notes."
    visual, visual_meta = teacher.generate(image_prompt, GraphAnnotation, image_path)
    audit_meta = None
    if audit_visual_graph:
        audit_prompt = f"Independently audit the proposed graph against the image. Remove hallucinated nodes, fix instance bindings and relation directions, add clearly omitted relations, and mark ambiguous relations uncertain. Do not trust the draft. {GRAPH_RULES}\nDraft graph: {visual.graph.model_dump_json()}"
        visual, audit_meta = teacher.generate(audit_prompt, GraphAnnotation, image_path)
    edge_meta = None
    if audit_edge_candidates:
        visual.graph, edge_meta = review_edges(teacher, image_path, visual.graph)
    text_prompt = f"Parse ONLY this caption into a semantic graph, without access to its image: {json.dumps(caption)}. {GRAPH_RULES} Every text node box must be null. Return two equivalent paraphrases and four plausible single-edit counterfactual captions, with a separately parsed graph for each. Preserve the object vocabulary when reversing roles. Use plausible role reversals, attribute swaps or predicate changes rather than nonsensical negatives. Candidate graphs must reflect their own texts, not the source caption. Each counterfactual changes exactly one semantic fact, not merely word order."
    textual, text_meta = teacher.generate(text_prompt, TextAnnotation)
    alternatives = [caption] + [candidate.text for candidate in textual.candidates]
    candidate_order = list(range(len(alternatives)))
    order_seed = int(hashlib.sha256((image_digest + caption).encode()).hexdigest()[:16], 16)
    random.Random(order_seed).shuffle(candidate_order)
    verify_prompt = "Judge each caption independently against the visible image. Return one verdict per index. Entailed means visibly supported; contradicted means visibly false, not merely absent from the image description; otherwise uncertain. Do not infer which candidate is the original or assume that any candidate is correct. Inspect agent/patient roles and object instances carefully.\n" + json.dumps([{"index": i, "caption": alternatives[original]} for i, original in enumerate(candidate_order)])
    verification, verify_meta = teacher.generate(verify_prompt, Verification, image_path)
    indices = [verdict.index for verdict in verification.verdicts]
    if sorted(indices) != list(range(len(alternatives))):
        raise ValueError("Verifier must return every candidate index exactly once")
    verdicts = {candidate_order[v.index]: v for v in verification.verdicts}
    if verdicts[0].status != "entailed":
        return []
    graphs = [visual.graph, textual.graph] + [c.graph for c in textual.candidates]
    if any(len(graph.nodes) > max_nodes for graph in graphs):
        raise ValueError("Teacher exceeded max_nodes; rejecting rather than truncating")
    for graph in [textual.graph] + [c.graph for c in textual.candidates]:
        if any(node.box is not None for node in graph.nodes):
            raise ValueError("Text-only teacher invented visual coordinates")
    negatives = [NegativeCaption(text=c.text, graph=c.graph, verified=True, edit_type=c.edit_type)
                 for i, c in enumerate(textual.candidates, 1) if c.kind == "counterfactual" and verdicts[i].status == "contradicted"]
    provenance = {"image_sha256": image_digest, "image_teacher": visual_meta, "visual_audit": audit_meta, "edge_audit": edge_meta, "text_teacher": text_meta,
                  "verifier": verify_meta, "verification": verification.model_dump(), "candidate_order": candidate_order, "evidence": visual.evidence, "uncertain_details": visual.uncertain_details,
                  "annotation_status": "model_generated_not_human_ground_truth"}
    rows = [Example(id=example_id, image_path=str(image_path), caption=caption, group_id=image_digest, source_group=source_group or image_digest,
                    image_graph=visual.graph, text_graph=textual.graph, negatives=negatives, provenance=provenance)]
    for i, candidate in enumerate(textual.candidates, 1):
        if candidate.kind == "paraphrase" and verdicts[i].status == "entailed":
            rows.append(Example(id=f"{example_id}-paraphrase{i}", image_path=str(image_path), caption=candidate.text, group_id=image_digest,
                source_group=source_group or image_digest, image_graph=visual.graph, text_graph=candidate.graph, negatives=negatives, provenance=provenance))
    return rows

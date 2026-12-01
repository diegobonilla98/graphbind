from concurrent.futures import ThreadPoolExecutor
import json
import pytest
from PIL import Image
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel, strict_json_schema
from graphbind.image_annotation import annotate_images, audit_image_edges, ontology_schema, validate_relation_consistency
from graphbind.image_data import ImageSource
from graphbind.schema import Edge, SceneGraph
from graphbind.teacher import GraphAnnotation, TeacherBudgetExceeded, Verification, Verdict


class Response:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self.data


class Session:
    def __init__(self, provider="openai", complete=True):
        self.calls = []
        self.provider, self.complete = provider, complete

    def post(self, endpoint, headers, json, timeout):
        self.calls.append({"endpoint": endpoint, "payload": json})
        graph = '{"graph":{"nodes":[],"edges":[]},"evidence":[],"uncertain_details":[]}'
        if self.provider == "openai":
            return Response({"status": "completed" if self.complete else "incomplete", "id": "mock-response", "model": "mock-model",
                "usage": {"input_tokens": 100, "output_tokens": 50},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": graph}]}]})
        return Response({"candidates": [{"finishReason": "STOP" if self.complete else "MAX_TOKENS", "content": {"parts": [{"text": graph}]}}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 40, "thoughtsTokenCount": 10}, "modelVersion": "mock-model"})


def test_reservations_are_atomic_across_workers_and_restart(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    ledger = RequestLedger(path, max_calls=5, max_usd=0.5, requests_per_minute=100)

    def reserve(i):
        try:
            ledger.reserve(str(i), TeacherModel(), 0.1)
            return True
        except TeacherBudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(reserve, range(20)))
    assert sum(results) == 5
    assert ledger.summary()["requests"] == 5
    restarted = RequestLedger(path, 5, 0.5, 100)
    with pytest.raises(TeacherBudgetExceeded):
        restarted.reserve("extra", TeacherModel(), 0.1)


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_native_schema_usage_and_concurrent_cache(tmp_path, monkeypatch, provider):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-never-persist")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-never-persist")
    session = Session(provider)
    ledger = RequestLedger(tmp_path / "budget.sqlite3", 4, 1., 100)
    model = TeacherModel(provider=provider, model="mock-model")
    client = StructuredImageTeacher(model, ledger, tmp_path / "cache", session=session, allow_paid_calls=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: client.generate("Inspect", GraphAnnotation), range(4)))
    assert len(session.calls) == 1
    assert sum(not meta["cache_hit"] for _, meta in results) == 1
    assert results[0][1]["usage"]["output_tokens"] == 50
    payload = session.calls[0]["payload"]
    assert ("text" in payload) == (provider == "openai")
    assert ledger.summary()["states"] == {"completed": 1}
    for path in (tmp_path / "cache").glob("*.json"):
        assert "test-key-never-persist" not in path.read_text()


def test_paid_switch_incomplete_output_and_fixed_ontology(tmp_path, vocabulary, monkeypatch):
    ledger = RequestLedger(tmp_path / "budget.sqlite3", 3, 1., 100)
    teacher = StructuredImageTeacher(TeacherModel(), ledger, tmp_path / "cache", session=Session(complete=False))
    with pytest.raises(RuntimeError, match="disabled"):
        teacher.generate("Inspect", GraphAnnotation)
    assert ledger.summary()["requests"] == 0
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    teacher.allow_paid_calls = True
    with pytest.raises(RuntimeError, match="incomplete"):
        teacher.generate("Inspect", GraphAnnotation)
    assert ledger.summary()["states"] == {"invalid_output": 1}
    schema = strict_json_schema(ontology_schema(vocabulary))
    node = schema["$defs"]["Node"]
    assert node["properties"]["label"]["enum"] == list(vocabulary.objects[2:])
    assert set(node["required"]) == set(node["properties"])
    assert "prefixItems" not in json.dumps(schema)


def test_edge_audit_chunks_preserve_all_candidates(tmp_path, graph):
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)

    class Reviewer:
        def generate(self, prompt, schema, image_path):
            candidates = json.loads(prompt.split("\nCandidates: ")[1])
            return Verification(verdicts=[Verdict(index=i, status="uncertain", evidence="ambiguous") for i in range(len(candidates))]), {}

    audited, records = audit_image_edges(Reviewer(), str(path), graph, chunk_size=1)
    assert len(audited.edges) == 4 and len(records) == 4
    assert all(e.status == "uncertain" for e in audited.edges)
    assert audited.edges_complete is False


def test_image_pipeline_resume_and_uncertainty(tmp_path, vocabulary, graph):
    class Teacher:
        model = TeacherModel()
        max_output_tokens = 8192

        def __init__(self):
            self.ledger = RequestLedger(tmp_path / "budget.sqlite3", 20, 1., 100)
            self.calls = []

        def generate(self, prompt, schema, image_path, json_schema=None):
            self.calls.append(prompt)
            if schema is GraphAnnotation:
                return GraphAnnotation(graph=graph.model_copy(deep=True)), {"cache_key": "fake"}
            candidates = json.loads(prompt.split("\nCandidates: ")[1])
            return Verification(verdicts=[Verdict(index=i, status="uncertain", evidence="ambiguous") for i in range(len(candidates))]), {}

    sources = []
    for i, split in enumerate(["train", "val"]):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (8, 8), (i * 100, 0, 0)).save(path)
        sources.append(ImageSource(id=str(i), image_path=str(path), source_group=str(i), split=split))
    teacher = Teacher()
    first = annotate_images(sources, teacher, teacher, vocabulary, tmp_path / "rows", workers=2)
    calls = len(teacher.calls)
    second = annotate_images(sources, teacher, teacher, vocabulary, tmp_path / "rows", workers=2)
    assert first["completed"] == second["completed"] == 2
    assert len(teacher.calls) == calls == 6
    row = json.loads((tmp_path / "rows/train.jsonl").read_text())
    assert row["review_status"] == "unreviewed"
    assert row["graph"]["nodes_complete"] is False
    assert all(e["status"] == "uncertain" for e in row["graph"]["edges"])


def test_directional_consistency_rejects_conflicts_without_completing_unknowns(vocabulary, graph):
    source, target = [n.id for n in graph.nodes]
    legal = SceneGraph(nodes=graph.nodes, edges=[
        Edge(source=source, target=target, predicate="left of"),
        Edge(source=target, target=source, predicate="right of"),
        Edge(source=source, target=target, predicate="near"),
        Edge(source=target, target=source, predicate="near")])
    validate_relation_consistency(legal, vocabulary)
    assert len(legal.edges) == 4
    for conflicting in [Edge(source=target, target=source, predicate="left of"),
                        Edge(source=source, target=target, predicate="right of")]:
        bad = legal.model_copy(deep=True)
        bad.edges.append(conflicting)
        with pytest.raises(ValueError, match="Contradictory"):
            validate_relation_consistency(bad, vocabulary)
        conflicting.status = "uncertain"
        validate_relation_consistency(bad, vocabulary)

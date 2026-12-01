import json
import pytest
from graphbind.schema import SceneGraph
from graphbind.teacher import GeminiTeacher, GraphAnnotation, TeacherBudgetExceeded, Verification, Verdict, review_edges


class FakeResponse:
    status_code = 200

    def __init__(self, finish="STOP"):
        self.finish = finish

    def raise_for_status(self):
        return None

    def json(self):
        return {"candidates": [{"finishReason": self.finish, "content": {"parts": [{"text": json.dumps({"graph": {"nodes": [], "edges": []}, "evidence": [], "uncertain_details": []})}]}}], "modelVersion": "mock-model", "usageMetadata": {"totalTokenCount": 20}}


class FakeSession:
    def __init__(self, finish="STOP"):
        self.calls = []
        self.finish = finish

    def post(self, endpoint, headers, json, timeout):
        self.calls.append({"endpoint": endpoint, "headers": headers, "payload": json})
        return FakeResponse(self.finish)


def test_teacher_cache_and_native_request(tmp_path):
    session = FakeSession()
    teacher = GeminiTeacher(cache_dir=tmp_path, max_calls=1, api_key="test-only-not-a-secret", session=session)
    first, metadata = teacher.generate("Inspect image", GraphAnnotation)
    second, cached = teacher.generate("Inspect image", GraphAnnotation)
    assert len(session.calls) == 1
    assert metadata["cache_hit"] is False and cached["cache_hit"] is True
    assert first == second
    payload = session.calls[0]["payload"]
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseJsonSchema" in payload["generationConfig"]
    assert "test-only-not-a-secret" not in (tmp_path / "requests.jsonl").read_text()
    teacher2 = GeminiTeacher(cache_dir=tmp_path, max_calls=1, api_key="test", session=session)
    with pytest.raises(TeacherBudgetExceeded):
        teacher2.generate("Different uncached request", GraphAnnotation)


def test_teacher_rejects_truncated_output(tmp_path):
    teacher = GeminiTeacher(cache_dir=tmp_path, max_calls=1, api_key="test", session=FakeSession("MAX_TOKENS"))
    with pytest.raises(RuntimeError):
        teacher.generate("Inspect", GraphAnnotation)
    assert len(list(tmp_path.glob("*.json"))) == 0


def test_teacher_disabled_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    teacher = GeminiTeacher(cache_dir=tmp_path, session=FakeSession())
    with pytest.raises(RuntimeError):
        teacher.generate("Inspect", GraphAnnotation)


def test_edge_verifier_supplies_explicit_negatives(tmp_path, graph):
    class FakeTeacher:
        def generate(self, prompt, schema, image_path):
            candidates = json.loads(prompt.split("\nCandidates: ")[1])
            verdicts = [Verdict(index=i, status="entailed" if i < 2 else "contradicted", evidence="Mock visual verification") for i in range(len(candidates))]
            return Verification(verdicts=verdicts), {"cache_key": "mock"}
    reviewed, metadata = review_edges(FakeTeacher(), tmp_path / "unused.png", graph)
    assert len(reviewed.edges) == 4
    assert sum(e.status == "absent" for e in reviewed.edges) == 2
    assert reviewed.edges_complete is False

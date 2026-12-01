from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import base64
import fcntl
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
import requests
from PIL import Image
from .image_data import atomic_json
from .schema import StrictModel
from .teacher import TeacherBudgetExceeded


class AwaitingBatch(RuntimeError):
    pass


@dataclass(frozen=True)
class TeacherModel:
    provider: str = "openai"
    model: str = "gpt-6-luna"
    input_usd_per_million: float = 0.10
    output_usd_per_million: float = 0.50
    reasoning_effort: str | None = "low"
    cached_input_usd_per_million: float | None = None

    def __post_init__(self):
        if self.provider not in {"openai", "gemini"} or not self.model:
            raise ValueError("Teacher provider must be openai or gemini with an explicit model ID")
        if min(self.input_usd_per_million, self.output_usd_per_million) < 0:
            raise ValueError("Teacher token prices must be nonnegative")
        if self.cached_input_usd_per_million is not None and not 0 <= self.cached_input_usd_per_million <= self.input_usd_per_million:
            raise ValueError("Cached input price must be between zero and the standard input price")


def token_cost(model: TeacherModel, usage: dict) -> float:
    cached=usage.get('cached_input_tokens',0)
    if not 0<=cached<=usage['input_tokens']:
        raise ValueError('Cached input count must be within total input tokens')
    cached_rate=model.input_usd_per_million if model.cached_input_usd_per_million is None else model.cached_input_usd_per_million
    return ((usage['input_tokens']-cached)*model.input_usd_per_million+cached*cached_rate+
        usage['output_tokens']*model.output_usd_per_million)/1e6


@contextmanager
def exclusive_file(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class RequestLedger:
    def __init__(self, path: str | Path, max_calls: int, max_usd: float, requests_per_minute: int = 60):
        if min(max_calls, max_usd, requests_per_minute) <= 0:
            raise ValueError("Annotation call, cost, and rate limits must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_calls, self.max_usd, self.rpm = max_calls, max_usd, requests_per_minute
        with self.connect() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, timestamp REAL, cache_key TEXT, provider TEXT, model TEXT, reserved_usd REAL, charged_usd REAL, status TEXT, usage TEXT)")

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def reserve(self, key: str, model: TeacherModel, ceiling: float) -> int:
        while True:
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                count, charged = connection.execute("SELECT COUNT(*), COALESCE(SUM(charged_usd), 0) FROM requests").fetchone()
                if count >= self.max_calls or charged + ceiling > self.max_usd:
                    raise TeacherBudgetExceeded("Shared persistent annotation request/cost reservation budget reached")
                recent, oldest = connection.execute("SELECT COUNT(*), MIN(timestamp) FROM requests WHERE timestamp > ?", (time.time() - 60,)).fetchone()
                if recent < self.rpm:
                    cursor = connection.execute("INSERT INTO requests(timestamp,cache_key,provider,model,reserved_usd,charged_usd,status) VALUES(?,?,?,?,?,?,?)",
                        (time.time(), key, model.provider, model.model, ceiling, ceiling, "reserved"))
                    return cursor.lastrowid
            time.sleep(max(0.05, min(60, oldest + 60.05 - time.time())))

    def settle(self, request_id: int, status: str, usage: dict | None = None, cost: float | None = None):
        with self.connect() as connection:
            if cost is None:
                connection.execute("UPDATE requests SET status=?, usage=? WHERE id=?", (status, json.dumps(usage or {}), request_id))
            else:
                connection.execute("UPDATE requests SET status=?, usage=?, charged_usd=? WHERE id=?", (status, json.dumps(usage or {}), cost, request_id))

    def summary(self) -> dict:
        with self.connect() as connection:
            count, charged = connection.execute("SELECT COUNT(*), COALESCE(SUM(charged_usd),0) FROM requests").fetchone()
            states = dict(connection.execute("SELECT status,COUNT(*) FROM requests GROUP BY status").fetchall())
        return {"requests": count, "charged_or_reserved_usd": charged, "states": states,
                "max_calls": self.max_calls, "max_usd": self.max_usd}


def strict_json_schema(schema: dict) -> dict:
    result = deepcopy(schema)

    def visit(value):
        if isinstance(value, dict):
            value.pop("default", None)
            if "prefixItems" in value:
                entries = value.pop("prefixItems")
                if not entries or any(entry != entries[0] for entry in entries):
                    raise ValueError("Structured output only supports homogeneous fixed-length tuples")
                value["items"] = entries[0]
            if value.get("type") == "object":
                value["additionalProperties"] = False
                value["required"] = list(value.get("properties", {}))
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(result)
    return result


class StructuredImageTeacher:
    def __init__(self, model: TeacherModel, ledger: RequestLedger, cache_dir: str | Path,
                 max_output_tokens: int = 8192, retries: int = 2, timeout: float = 180,
                 session=None, allow_paid_calls: bool = False, image_token_ceiling: int = 20000):
        self.model, self.ledger = model, ledger
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.max_output_tokens, self.retries, self.timeout = max_output_tokens, retries, timeout
        self.session, self.allow_paid_calls, self.image_token_ceiling = session, allow_paid_calls, image_token_ceiling
        self.local = threading.local()
        if max_output_tokens < 1 or retries < 0 or image_token_ceiling < 1:
            raise ValueError("Invalid annotation token or retry limits")

    @property
    def last_cache_key(self) -> str | None:
        return getattr(self.local,'cache_key',None)

    def usage_from_response(self, raw: dict) -> dict:
        if self.model.provider=='openai':
            usage=raw['usage']
            return {'input_tokens':usage['input_tokens'],'output_tokens':usage['output_tokens'],
                'cached_input_tokens':usage.get('input_tokens_details',{}).get('cached_tokens',0),
                'reasoning_output_tokens':usage.get('output_tokens_details',{}).get('reasoning_tokens',0)}
        usage=raw['usageMetadata']
        return {'input_tokens':usage['promptTokenCount'],
            'output_tokens':usage.get('candidatesTokenCount',0)+usage.get('thoughtsTokenCount',0)}

    def prepare_request(self, prompt: str, schema: type[StrictModel], image_path: str | Path | None = None,
                        json_schema: dict | None = None) -> tuple[dict,str | None,str]:
        structure = strict_json_schema(json_schema or schema.model_json_schema())
        encoded = None
        if image_path is not None:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image.thumbnail((1024, 1024))
                buffer = BytesIO()
                image.save(buffer, "JPEG", quality=90)
            encoded = base64.b64encode(buffer.getvalue()).decode()
        signature = {"provider": self.model.provider, "model": self.model.model,
                     "reasoning": self.model.reasoning_effort, "prompt": prompt, "schema": structure,
                     "image": encoded, "max_output_tokens": self.max_output_tokens, "version": 1}
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        return structure,encoded,key

    def generate(self, prompt: str, schema: type[StrictModel], image_path: str | Path | None = None,
                 json_schema: dict | None = None):
        structure,encoded,key=self.prepare_request(prompt,schema,image_path,json_schema)
        self.local.cache_key=key
        destination = self.cache / f"{key}.json"
        with exclusive_file(self.cache / f"{key}.lock"):
            if destination.exists():
                saved = json.loads(destination.read_text())
                return schema.model_validate(saved["parsed"]), {"cache_key": key, "cache_hit": True, **saved["metadata"]}
            if not self.allow_paid_calls:
                raise RuntimeError("Paid annotation is disabled; enable allow_paid_calls in the reviewed configuration")
            environment = "OPENAI_API_KEY" if self.model.provider == "openai" else "GEMINI_API_KEY"
            api_key = os.environ.get(environment)
            if not api_key:
                raise RuntimeError(f"Missing {environment}; activate the configured DGX environment")
            text_ceiling = len(prompt.encode()) + len(json.dumps(structure).encode()) + 2048
            input_ceiling = text_ceiling + (self.image_token_ceiling if encoded else 0)
            cost_ceiling = (input_ceiling * self.model.input_usd_per_million + self.max_output_tokens * self.model.output_usd_per_million) / 1e6
            for attempt in range(self.retries + 1):
                request_id = self.ledger.reserve(key, self.model, cost_ceiling)
                if self.session is None:
                    if not hasattr(self.local, "session"):
                        self.local.session = requests.Session()
                    session = self.local.session
                else:
                    session = self.session
                try:
                    raw = self._request(session, api_key, prompt, structure, encoded)
                    atomic_json(self.cache / f"{key}.{request_id}.response.json", raw)
                    usage = self.usage_from_response(raw)
                    cost = token_cost(self.model,usage)
                    self.ledger.settle(request_id, "received", usage, cost)
                    if usage["input_tokens"] > input_ceiling or usage["output_tokens"] > self.max_output_tokens:
                        raise TeacherBudgetExceeded("Provider exceeded configured token reservation ceilings; stop and revise budget settings")
                    usage, metadata, text = self._parse(raw)
                    parsed = schema.model_validate_json(text)
                    metadata.update(provider=self.model.provider, model=self.model.model, usage=usage, estimated_usd=cost)
                    atomic_json(destination, {"parsed": parsed.model_dump(), "metadata": metadata, "raw": raw})
                    self.ledger.settle(request_id, "completed", usage, cost)
                    return parsed, {"cache_key": key, "cache_hit": False, **metadata}
                except (requests.ConnectionError, requests.Timeout):
                    self.ledger.settle(request_id, "transport_error")
                    if attempt == self.retries:
                        raise
                except requests.HTTPError as error:
                    self.ledger.settle(request_id, f"http_{error.response.status_code}")
                    if error.response.status_code not in {429, 500, 502, 503, 504} or attempt == self.retries:
                        raise
                except (ValueError, RuntimeError, KeyError):
                    self.ledger.settle(request_id, "invalid_output")
                    raise
                time.sleep(min(30, 2 ** attempt + random.random()))
        raise RuntimeError("Annotation attempts exhausted")

    def _request(self, session, api_key, prompt, structure, encoded):
        if self.model.provider == "openai":
            content = [{"type": "input_text", "text": prompt}]
            if encoded:
                content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "high"})
            payload = {"model": self.model.model, "input": [{"role": "user", "content": content}],
                       "text": {"format": {"type": "json_schema", "name": "annotation", "strict": True, "schema": structure}},
                       "max_output_tokens": self.max_output_tokens, "store": False}
            if self.model.reasoning_effort is not None:
                payload['reasoning']={'effort':self.model.reasoning_effort}
            response = session.post("https://api.openai.com/v1/responses", headers={"Authorization": f"Bearer {api_key}"}, json=payload, timeout=self.timeout)
        else:
            parts = [{"text": prompt}]
            if encoded:
                parts.append({"inlineData": {"mimeType": "image/jpeg", "data": encoded}})
            payload = {"contents": [{"role": "user", "parts": parts}],
                       "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": structure,
                           "maxOutputTokens": self.max_output_tokens,
                           "thinkingConfig": {"thinkingLevel": self.model.reasoning_effort}}}
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model.model}:generateContent"
            response = session.post(endpoint, headers={"x-goog-api-key": api_key}, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def _parse(self, raw: dict):
        if self.model.provider == "openai":
            if raw.get("status") != "completed":
                raise RuntimeError("OpenAI output was incomplete or blocked")
            pieces = [part for item in raw.get("output", []) if item.get("type") == "message" for part in item.get("content", [])]
            if any(p.get("type") == "refusal" for p in pieces):
                raise RuntimeError("OpenAI declined the annotation; no graph accepted")
            text = "".join(p["text"] for p in pieces if p.get("type") == "output_text")
            return self.usage_from_response(raw), {"model_version": raw["model"], "response_id": raw["id"]}, text
        candidates = raw.get("candidates", [])
        if not candidates or candidates[0].get("finishReason") != "STOP":
            raise RuntimeError("Gemini output was incomplete or blocked")
        text = "".join(p.get("text", "") for p in candidates[0].get("content", {}).get("parts", []) if not p.get("thought"))
        return self.usage_from_response(raw), {"model_version": raw.get("modelVersion", self.model.model), "response_id": raw.get("responseId")}, text

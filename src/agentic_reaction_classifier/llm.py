"""LLM clients (Gemini and Claude) with one interface: structured-output calls, prompt
caching, retries, and a usage / cost / latency record per call.

Full traces: set ARC_TRACE_DIR to a folder and every request (system prompt stored once per
hash under systems/, user prompt, schema, settings) and every full raw response (answer,
thought summaries, usage, full error text) is appended, untruncated, to <dir>/calls.jsonl.
Batch requests and responses are joined by (batch_job, index)."""

from __future__ import annotations

import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# USD per million tokens, ai.google.dev/gemini-api/docs/pricing as of 2026-10-03.
# Gemini 3.8 Flash doubles from 2027-01-01.
PRICES = {
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75, "cached": 0.075, "storage_per_hour": 0.50,
                         "batch_input": 0.375, "batch_output": 1.875},
    "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00, "cached": 0.20, "storage_per_hour": 4.50,
                               "batch_input": 1.00, "batch_output": 6.00},
    # Claude API pricing as of 2026-10-03; the older Opus models can serve refusal fallbacks
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cached": 0.20, "cache_write_5m": 5.00, "cache_write_1h": 8.00},
    "claude-opus-5": {"input": 5.00, "output": 25.00, "cached": 0.50, "cache_write_5m": 6.25, "cache_write_1h": 10.00},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00, "cached": 0.50, "cache_write_5m": 6.25, "cache_write_1h": 10.00},
}
_BATCH_DONE = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
_INLINE_LIMIT = 15_000_000  # bytes per batch job (the API allows 20 MB of inline requests)
_RETRY_DELAYS = (5.0, 20.0, 60.0)
_RETRY_STATUS = {408, 429, 500, 502, 503, 504, 529}
_TRACE_LOCK = threading.Lock()


def trace_dir() -> Path | None:
    """The folder for full traces (ARC_TRACE_DIR), read at call time; None when tracing is off."""
    d = os.environ.get("ARC_TRACE_DIR")
    return Path(d) if d else None


def _trace(rec: dict, system: str | None = None) -> None:
    d = trace_dir()
    if d is None:
        return
    import hashlib
    (d / "systems").mkdir(parents=True, exist_ok=True)
    if system is not None:
        h = hashlib.sha256(system.encode()).hexdigest()[:16]
        f = d / "systems" / f"{h}.txt"
        if not f.exists():
            f.write_text(system, encoding="utf-8")
        rec["system_sha"] = h
    rec["t"] = time.time()
    line = json.dumps(rec, default=str) + "\n"
    with _TRACE_LOCK, open(d / "calls.jsonl", "a", encoding="utf-8") as fh:
        fh.write(line)


def _dump(resp) -> Any:
    try:
        return resp.model_dump(mode="json", exclude_none=True)
    except Exception:  # noqa: BLE001
        return repr(resp)


def api_key(envs: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY")) -> str:
    """The first API key set in the environment variables `envs`."""
    for env in envs:
        if os.environ.get(env):
            return os.environ[env]
    raise RuntimeError(f"No API key: set {' or '.join(envs)}")


def make_client(model: str, thinking_level: str, key: str | None = None):
    """A `Claude` client for claude-* models, else a `Gemini` client."""
    return (Claude if model.startswith("claude") else Gemini)(model, thinking_level, key)


def _cost(model: str, fresh: int, cached: int, output: int, batch: bool = False) -> float | None:
    """Batch API: half price on fresh input and output; cache hits stay at the caching rate."""
    p = PRICES.get(model)
    if p is None:
        return None
    i, o = (p["batch_input"], p["batch_output"]) if batch else (p["input"], p["output"])
    return (fresh * i + cached * p["cached"] + output * o) / 1e6


def to_openapi(schema: dict) -> dict:
    """JSON schema -> the OpenAPI-style `response_schema` the Batch API honours (it silently
    ignores `response_json_schema`; checked 2026-10-03)."""
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k == "type":
            out["type"] = str(v).upper()
        elif k == "properties":
            out["properties"] = {n: to_openapi(sub) for n, sub in v.items()}
            out["property_ordering"] = list(v)
        elif k == "items":
            out["items"] = to_openapi(v)
        elif k in ("required", "enum", "description"):
            out[k] = v
    return out


def _usage_record(resp, model: str, batch: bool) -> dict:
    um = resp.usage_metadata
    prompt, cached = int(um.prompt_token_count or 0), int(um.cached_content_token_count or 0)
    out = int(um.candidates_token_count or 0) + int(um.thoughts_token_count or 0)
    return {"prompt_tokens": prompt, "cached_tokens": cached, "output_tokens": out,
            "thinking_tokens": int(um.thoughts_token_count or 0),
            "finish_reason": str(resp.candidates[0].finish_reason) if resp.candidates else None,
            "cost_usd": _cost(model, prompt - cached, cached, out, batch)}


def _retryable(e: Exception) -> bool:
    status = getattr(e, "code", None) or getattr(e, "status_code", None)
    return (isinstance(status, int) and status in _RETRY_STATUS) or type(e).__name__ in {
        "ServerError", "ConnectError", "ConnectTimeout", "ReadError", "ReadTimeout", "WriteError", "WriteTimeout",
        "PoolTimeout", "RemoteProtocolError", "ConnectionError", "ConnectionResetError", "TimeoutError",
        "APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError", "OverloadedError"}


class Gemini:
    def __init__(self, model: str, thinking_level: str, key: str | None = None) -> None:
        from google import genai
        self.model = model
        self.thinking_level = thinking_level
        self.client = genai.Client(api_key=key or api_key())
        self.cache_name: str | None = None
        self.cache_system: str | None = None
        self._cache_t0 = 0.0
        self._cache_tokens = 0
        self.caches: dict[str, dict] = {}  # routed mode: system prompt -> {"name", "t0", "tokens"}
        self.records: list[dict] = []

    # ---- several explicit caches at once (routed mode: one per busy sub class, one for the router)
    def open_caches(self, systems: list[str], ttl_s: int) -> None:
        """One explicit cache per system prompt not cached yet (created in parallel). A failed
        creation is skipped: those calls send the prompt inline (implicit caching)."""
        from google.genai import types

        def create(system: str):
            try:
                return system, self.client.caches.create(model=self.model, config=types.CreateCachedContentConfig(
                    system_instruction=system, ttl=f"{ttl_s}s", display_name="agentic-reaction-classifier"))
            except Exception:  # noqa: BLE001
                return system, None
        todo = [sy for sy in dict.fromkeys(systems) if sy not in self.caches]
        if not todo:
            return
        with ThreadPoolExecutor(max_workers=min(8, len(todo))) as ex:
            for system, cache in ex.map(create, todo):
                if cache is None:
                    continue
                tokens = int(getattr(cache.usage_metadata, "total_token_count", 0) or 0)
                self.caches[system] = {"name": cache.name, "t0": time.time(), "tokens": tokens}
                self.records.append({"kind": "cache_create", "tokens": tokens, "cost_usd": _cost(self.model, tokens, 0, 0)})

    def attach_caches(self, states: dict[str, dict]) -> None:
        """Re-attach caches listed by `caches` of an earlier process (system prompt -> state)."""
        self.caches.update(states)

    def refresh_caches(self, ttl_s: int) -> None:
        from google.genai import types
        for system, c in list(self.caches.items()):
            try:
                self.client.caches.update(name=c["name"], config=types.UpdateCachedContentConfig(ttl=f"{ttl_s}s"))
            except Exception:  # noqa: BLE001 - expired: later calls send the prompt inline
                self.caches.pop(system)

    def close_caches(self) -> None:
        rate = PRICES.get(self.model, {}).get("storage_per_hour")
        for c in self.caches.values():
            try:
                self.client.caches.delete(name=c["name"])
            except Exception:  # noqa: BLE001 - already expired
                pass
            hours = (time.time() - c["t0"]) / 3600
            self.records.append({"kind": "cache_storage", "tokens": c["tokens"], "hours": round(hours, 3),
                                 "cost_usd": None if rate is None else c["tokens"] * hours * rate / 1e6})
        self.caches = {}

    def _cached_name(self, system: str) -> str | None:
        if system in self.caches:
            return self.caches[system]["name"]
        return self.cache_name if self.cache_name and system == self.cache_system else None

    def open_cache(self, system: str, ttl_s: int) -> None:
        """Explicit cache for the static system prompt (the full taxonomy)."""
        from google.genai import types
        cache = self.client.caches.create(model=self.model, config=types.CreateCachedContentConfig(
            system_instruction=system, ttl=f"{ttl_s}s", display_name="agentic-reaction-classifier"))
        self.cache_name, self.cache_system = cache.name, system
        self._cache_t0 = time.time()
        self._cache_tokens = int(getattr(cache.usage_metadata, "total_token_count", 0) or 0)
        # assumption: creation bills the cached tokens once at the input rate
        self.records.append({"kind": "cache_create", "tokens": self._cache_tokens,
                             "cost_usd": _cost(self.model, self._cache_tokens, 0, 0)})

    def attach_cache(self, state: dict, system: str, ttl_s: int) -> bool:
        """Reuse a cache created by an earlier process (from `cache_state()`); False if it is gone."""
        from google.genai import types
        try:
            self.client.caches.update(name=state["name"], config=types.UpdateCachedContentConfig(ttl=f"{ttl_s}s"))
        except Exception:  # noqa: BLE001 - expired or deleted
            return False
        self.cache_name, self.cache_system = state["name"], system
        self._cache_t0, self._cache_tokens = state["created_at"], state["tokens"]
        return True

    def refresh_cache(self, ttl_s: int) -> None:
        from google.genai import types
        if self.cache_name:
            try:
                self.client.caches.update(name=self.cache_name, config=types.UpdateCachedContentConfig(ttl=f"{ttl_s}s"))
            except Exception:  # noqa: BLE001 - expired: calls fall back to the uncached prompt below
                self.cache_name = self.cache_system = None

    def cache_state(self) -> dict | None:
        return {"name": self.cache_name, "created_at": self._cache_t0, "tokens": self._cache_tokens} \
            if self.cache_name else None

    def storage_cost_so_far(self) -> float:
        rate = PRICES.get(self.model, {}).get("storage_per_hour") or 0.0
        now = time.time()
        single = self._cache_tokens * (now - self._cache_t0) / 3600 * rate / 1e6 if self.cache_name else 0.0
        return single + sum(c["tokens"] * (now - c["t0"]) / 3600 * rate / 1e6 for c in self.caches.values())

    def close_cache(self) -> None:
        if not self.cache_name:
            return
        try:
            self.client.caches.delete(name=self.cache_name)
        finally:
            hours = (time.time() - self._cache_t0) / 3600
            rate = PRICES.get(self.model, {}).get("storage_per_hour")
            self.records.append({"kind": "cache_storage", "tokens": self._cache_tokens, "hours": round(hours, 3),
                                 "cost_usd": None if rate is None else self._cache_tokens * hours * rate / 1e6})
            self.cache_name = self.cache_system = None

    def generate_json(self, system: str, user: str, schema: dict, max_output_tokens: int = 65536,
                      label: str = "", thinking_level: str | None = None) -> tuple[str, dict]:
        """Returns (text, record). The record's `finish_reason` tells truncation
        (`MAX_TOKENS`) apart from a normal stop; `error` is set on failure. Without an explicit
        cache, Gemini's implicit caching still bills a repeated prompt prefix at the cached rate."""
        from google.genai import types
        level = thinking_level or self.thinking_level
        cfg: dict[str, Any] = {"thinking_config": types.ThinkingConfig(thinking_level=level, include_thoughts=True),
                               "max_output_tokens": max_output_tokens,
                               "response_mime_type": "application/json", "response_json_schema": schema}
        cached = self._cached_name(system)
        if cached:
            cfg["cached_content"] = cached
        else:
            cfg["system_instruction"] = system
        t0, attempt, text, err, resp, err_full = time.time(), 0, "", None, None, None
        while True:
            try:
                resp = self.client.models.generate_content(model=self.model, contents=user,
                                                           config=types.GenerateContentConfig(**cfg))
                text = resp.text or ""
                break
            except Exception as e:  # noqa: BLE001
                if attempt < len(_RETRY_DELAYS) and _retryable(e):
                    time.sleep(_RETRY_DELAYS[attempt] * (1 + 0.2 * random.random()))
                    attempt += 1
                    continue
                err = f"{type(e).__name__}: {str(e)[:300]}"
                err_full = f"{type(e).__name__}: {e}"
                break
        rec: dict[str, Any] = {"kind": "generate", "label": label, "model": self.model,
                               "thinking_level": level, "latency_s": round(time.time() - t0, 1),
                               "retries": attempt, "error": err}
        if resp is not None:
            rec.update(_usage_record(resp, self.model, batch=False))
        self.records.append(rec)
        _trace({"kind": "online", "label": label, "model": self.model, "thinking_level": level,
                "user": user, "schema": schema, "error": err_full,
                "response": _dump(resp) if resp is not None else None}, system)
        return text, rec

    # ---- Batch API (inline requests; one or more jobs per wave)
    def _request(self, system: str, user: str, schema: dict, max_output_tokens: int,
                 thinking_level: str | None = None) -> dict:
        cfg: dict[str, Any] = {"thinking_config": {"thinking_level": thinking_level or self.thinking_level,
                                                   "include_thoughts": True},
                               "max_output_tokens": max_output_tokens,
                               "response_mime_type": "application/json", "response_schema": to_openapi(schema)}
        cached = self._cached_name(system)
        if cached:
            cfg["cached_content"] = cached
        else:
            cfg["system_instruction"] = {"parts": [{"text": system}]}
        return {"contents": [{"parts": [{"text": user}], "role": "user"}], "config": cfg}

    def submit_batch(self, system: str | list[str], users: list[str], schema: dict, label: str,
                     max_output_tokens: int = 65536, thinking_level: str | None = None) -> list[dict]:
        """Submit the requests as one or more batch jobs (each under the inline size
        limit). `system` is one prompt for all requests or one per request. Returns
        [{"name": job, "n": requests}] in request order."""
        systems = system if isinstance(system, list) else [system] * len(users)
        reqs = [self._request(sy, u, schema, max_output_tokens, thinking_level) for sy, u in zip(systems, users)]
        jobs, chunk, size, chunk_src = [], [], 0, []
        for r, src in zip(reqs + [None], list(zip(systems, users)) + [None]):
            n = len(json.dumps(r)) if r is not None else 0
            if chunk and (r is None or size + n > _INLINE_LIMIT):
                job = self.client.batches.create(model=self.model, src=chunk,
                                                 config={"display_name": f"{label}-{len(jobs) + 1}"[:120]})
                jobs.append({"name": job.name, "n": len(chunk)})
                for i, (sy, u) in enumerate(chunk_src):
                    _trace({"kind": "batch_request", "label": label, "model": self.model,
                            "thinking_level": thinking_level or self.thinking_level, "batch_job": job.name,
                            "index": i, "user": u, "schema": schema}, sy)
                chunk_src = []
                chunk, size = [], 0
            if r is not None:
                chunk.append(r)
                chunk_src.append(src)
                size += n
        return jobs

    def batch_state(self, job_name: str) -> str:
        # A status check that hits a transient server error (503 etc.) must not kill a run that is
        # only waiting: retry for up to ~30 minutes before giving up.
        for delay in (10, 30, 60, 120, 300, 600, 600):
            try:
                return self.client.batches.get(name=job_name).state.name
            except Exception as e:  # noqa: BLE001
                if not _retryable(e):
                    raise
                time.sleep(delay)
        return self.client.batches.get(name=job_name).state.name

    def wait_batches(self, jobs: list[dict], poll_s: int = 60, deadline: float | None = None,
                     cache_ttl_s: int = 3600) -> str:
        """Poll until every job has ended ("done"), or `deadline` (epoch s) passes ("time")."""
        while True:
            states = [self.batch_state(j["name"]) for j in jobs]
            if all(s in _BATCH_DONE for s in states):
                return "done"
            if deadline is not None and time.time() + poll_s > deadline:
                return "time"
            self.refresh_cache(cache_ttl_s)  # keep the wave's caches alive while the jobs run
            self.refresh_caches(cache_ttl_s)
            time.sleep(poll_s)

    def batch_results(self, jobs: list[dict], label: str) -> list[tuple[str, dict]]:
        """(text, record) per request, in submission order; failed requests have `error` set."""
        out = []
        for j in jobs:
            job = self.client.batches.get(name=j["name"])
            responses = list(job.dest.inlined_responses or []) if job.dest else []
            for k in range(j["n"]):
                rec: dict[str, Any] = {"kind": "generate", "label": label, "model": self.model, "batch": True,
                                       "batch_job": j["name"], "thinking_level": self.thinking_level,
                                       "error": None, "latency_s": None}
                r = responses[k] if k < len(responses) else None
                text = ""
                if job.state.name != "JOB_STATE_SUCCEEDED" or r is None or r.response is None:
                    rec["error"] = f"{job.state.name}: {getattr(r, 'error', None) if r is not None else 'missing'}"
                else:
                    rec.update(_usage_record(r.response, self.model, batch=True))
                    try:
                        text = r.response.text or ""
                    except Exception:  # noqa: BLE001
                        text = ""
                self.records.append(rec)
                _trace({"kind": "batch_response", "label": label, "model": self.model, "batch_job": j["name"],
                        "index": k, "job_state": job.state.name,
                        "error": None if r is None else _dump(getattr(r, "error", None)),
                        "response": _dump(r.response) if r is not None and r.response is not None else None})
                out.append((text, rec))
        return out


# ---- Claude (Anthropic Messages API), same interface as `Gemini` minus the Batch API

def _claude_cost(model: str, u) -> float | None:
    p = PRICES.get(model)
    if p is None:
        return None
    cc = getattr(u, "cache_creation", None)
    w1 = int(getattr(cc, "ephemeral_1h_input_tokens", 0) or 0) if cc else 0
    w5 = int(getattr(u, "cache_creation_input_tokens", 0) or 0) - w1
    return (int(getattr(u, "input_tokens", 0) or 0) * p["input"] + int(getattr(u, "cache_read_input_tokens", 0) or 0)
            * p["cached"] + w5 * p["cache_write_5m"] + w1 * p["cache_write_1h"]
            + int(getattr(u, "output_tokens", 0) or 0) * p["output"]) / 1e6


_THINKING_ON = ("claude-opus-5", "claude-sonnet-5", "claude-fable-5", "claude-haiku-5")


class Claude:
    """`thinking_level` is the effort (LOW/MEDIUM/HIGH/XHIGH/MAX). The "cache" is Anthropic prompt
    caching: a 5-minute cache breakpoint on the system prompt, written by the first call and
    refreshed by every hit, so there is no cache object or storage cost. A request the model
    declines is re-run on Anthropic's fallback model (server-side fallback); the record names
    the served model and costs every hop at its own price. With ARC_TRACE_DIR set, thought
    summaries are also requested (this changes what is shown, not how the model thinks)."""

    MAX_OUTPUT = 64000

    def __init__(self, model: str, thinking_level: str, key: str | None = None) -> None:
        import anthropic
        self.model = model
        self.thinking_level = thinking_level
        self.client = anthropic.Anthropic(api_key=key or api_key(("ANTHROPIC_API_KEY",)),
                                          max_retries=0, timeout=1800.0)
        self.cache_name: str | None = None
        self.cache_system: str | None = None
        self.caches: dict[str, dict] = {}
        self.records: list[dict] = []

    def open_caches(self, systems: list[str], ttl_s: int) -> None:
        self.caches.update({sy: {"name": "prompt-cache"} for sy in systems})

    def attach_caches(self, states: dict[str, dict]) -> None:
        self.caches.update(states)

    def refresh_caches(self, ttl_s: int) -> None:
        pass

    def close_caches(self) -> None:
        self.caches = {}

    def open_cache(self, system: str, ttl_s: int) -> None:
        self.cache_name, self.cache_system = "prompt-cache", system

    def attach_cache(self, state: dict, system: str, ttl_s: int) -> bool:
        self.open_cache(system, ttl_s)
        return True

    def refresh_cache(self, ttl_s: int) -> None:
        pass

    def cache_state(self) -> dict | None:
        return None

    def storage_cost_so_far(self) -> float:
        return 0.0

    def close_cache(self) -> None:
        self.cache_name = self.cache_system = None

    def generate_json(self, system: str, user: str, schema: dict, max_output_tokens: int = 65536,
                      label: str = "", thinking_level: str | None = None) -> tuple[str, dict]:
        level = thinking_level or self.thinking_level
        block: dict[str, Any] = {"type": "text", "text": system}
        if (self.cache_name and system == self.cache_system) or system in self.caches:
            block["cache_control"] = {"type": "ephemeral"}
        t0, attempt, text, err, msg, err_full = time.time(), 0, "", None, None, None
        # thought summaries for the trace, only where thinking is on anyway (it is off by default on 4.x)
        extra: dict[str, Any] = {"thinking": {"type": "adaptive", "display": "summarized"}} \
            if trace_dir() and self.model.startswith(_THINKING_ON) else {}
        while True:
            try:
                with self.client.beta.messages.stream(
                        model=self.model, max_tokens=min(max_output_tokens, self.MAX_OUTPUT), system=[block],
                        messages=[{"role": "user", "content": user}],
                        output_config={"effort": level.lower(),
                                       "format": {"type": "json_schema", "schema": schema}},
                        betas=["server-side-fallback-2026-07-01"], fallbacks="default", **extra) as stream:
                    msg = stream.get_final_message()
                # a mid-stream decline leaves a partial answer before the switch: keep the fallback's
                last = max((i for i, b in enumerate(msg.content) if b.type == "fallback"), default=-1)
                text = "".join(b.text for b in msg.content[last + 1:] if b.type == "text")
                break
            except Exception as e:  # noqa: BLE001
                if attempt < len(_RETRY_DELAYS) and _retryable(e):
                    time.sleep(_RETRY_DELAYS[attempt] * (1 + 0.2 * random.random()))
                    attempt += 1
                    continue
                err = f"{type(e).__name__}: {str(e)[:300]}"
                err_full = f"{type(e).__name__}: {e}"
                break
        rec: dict[str, Any] = {"kind": "generate", "label": label, "model": self.model,
                               "thinking_level": level, "latency_s": round(time.time() - t0, 1),
                               "retries": attempt, "error": err}
        if msg is not None:
            rec.update(_claude_record(msg, self.model))
        self.records.append(rec)
        _trace({"kind": "online", "label": label, "model": self.model, "thinking_level": level,
                "user": user, "schema": schema, "error": err_full,
                "response": _dump(msg) if msg is not None else None}, system)
        return text, rec

    def submit_batch(self, *args, **kwargs):
        raise NotImplementedError("the batch mode needs a Gemini model")


def _claude_record(msg, model: str) -> dict:
    """Tokens and cost summed over the hops (`usage.iterations`) when a fallback served the request."""
    hops = list(getattr(msg.usage, "iterations", None) or [])
    units = [(getattr(h, "model", None) or model, h) for h in hops] or [(model, msg.usage)]

    def total(field: str) -> int:
        return sum(int(getattr(u, field, 0) or 0) for _m, u in units)

    costs = [_claude_cost(m, u) for m, u in units]
    cached, written = total("cache_read_input_tokens"), total("cache_creation_input_tokens")
    stop = msg.stop_reason
    sd = getattr(msg, "stop_details", None)
    if stop == "refusal" and sd is not None:
        stop = f"refusal:{getattr(sd, 'category', None)}"
    rec = {"prompt_tokens": total("input_tokens") + cached + written, "cached_tokens": cached,
           "cache_write_tokens": written, "output_tokens": total("output_tokens"), "thinking_tokens": None,
           "finish_reason": stop, "cost_usd": None if None in costs else sum(costs)}
    if any(getattr(h, "type", None) == "fallback_message" for h in hops):
        rec["served_model"] = msg.model
        rec["hops"] = [{"model": getattr(h, "model", None), "type": getattr(h, "type", None)} for h in hops]
    return rec

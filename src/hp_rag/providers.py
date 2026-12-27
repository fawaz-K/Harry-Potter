"""Lazy task dispatch. Keep cloud quotas, caches and structured adapters intact."""

import json
import logging
import re
import threading
import time
from functools import cached_property

import httpx
from pydantic import ValidationError

from .config import LOCAL
from .gemini import Gemini, prompt
from .groq_provider import GroqModel
from .nvidia_provider import NvidiaModel
from .openai_provider import OpenAIModel, strict_schema
from .performance import add, lease, llm_request, record, stage_name

log = logging.getLogger(__name__)


def task(llm, name):
    return llm.for_task(name) if hasattr(llm, "for_task") else llm


class LocalError(ConnectionError):
    pass


class Ollama:
    guard = None
    calls = tokens = wait_seconds = backoff_seconds = 0
    stream_callback = None

    def __init__(self, cfg, provider, queue):
        self.cfg, self.provider, self.queue = cfg, provider, queue
        self.model = cfg.qwen_model if provider == "qwen" else cfg.ollama_model
        if not re.fullmatch(
            r"http://(?:127\.0\.0\.1|\[::1\]|localhost)(?::\d+)?/?", cfg.ollama_url
        ):
            raise ValueError("Ollama requires a loopback URL")
        self.client = httpx.Client(
            base_url=cfg.ollama_url.rstrip("/") + "/api/",
            timeout=cfg.local_timeout,
            trust_env=False,
            follow_redirects=False,
        )
        self.events = []
        self.valid = self.invalid = 0
        self.loaded = False

    def api(self, path, body=None):
        try:
            r = self.client.get(path) if body is None else self.client.post(path, json=body)
            return r.raise_for_status().json()
        except httpx.HTTPError:
            raise LocalError(f"Ollama {path} failed. Check server and installed model.") from None

    @cached_property
    def identity(self):
        tag = self.model if ":" in self.model.split("/")[-1] else self.model + ":latest"
        row = next((r for r in self.api("tags")["models"] if r["name"] == tag), None)
        if not row or "cloud" in tag.lower() or row.get("remote_host"):
            raise LocalError("Install a local Ollama model before inference")
        info = self.api("show", dict(model=tag))
        if info.get("remote_host") or info.get("remote_model") or not info.get("model_info"):
            raise LocalError("Remote or unverified Ollama model refused")
        self.capabilities = set(info.get("capabilities", []))
        if "completion" not in self.capabilities:
            raise LocalError("Model does not support text generation")
        return tag, row["digest"], self.api("version")["version"]

    def count(self, text):
        # Conservative estimate for English fiction, JSON and non-ASCII text.
        return 96 + sum(
            max(1, (len(w.encode()) + 3) // 4)
            for w in re.findall(r"[A-Za-z]+|\d{1,3}|[^\s]|\n|[ \t]{2,}", text)
        )

    def placement(self):
        row = next((r for r in self.api("ps")["models"] if r["digest"] == self.identity[1]), None)
        if not row:
            raise LocalError("Model placement unavailable")
        self.loaded = True
        vram = row["size_vram"]
        cpu = vram < row["size"]
        if cpu and self.cfg.local_device != "cpu":
            log.warning("Ollama CPU fallback: %s of %s bytes on GPU", vram, row["size"])
            if self.cfg.local_device == "gpu" or not self.cfg.allow_cpu_fallback:
                raise LocalError("Full GPU offload required")
        if self.cfg.local_device == "cpu" and vram:
            raise LocalError("CPU placement requested but model uses GPU")
        return vram

    def unload(self):
        if self.loaded:
            self.api("generate", dict(model=self.model, keep_alive=0, stream=False))
            self.loaded = False

    def stream(self, messages, *, system="", limit=None, schema=None, think=False):
        c = self.cfg
        tag, _, _ = self.identity
        limit = limit or c.output_tokens
        if system:
            messages = [dict(role="system", content=system), *messages]
        budget = self.count("\n".join(m["content"] for m in messages)) + limit
        if budget > c.context_window:
            raise ValueError("Local prompt exceeds context budget. Refusing truncation.")
        options = dict(
            num_ctx=c.context_window,
            num_predict=limit,
            temperature=c.local_temperature,
            seed=c.seed,
        )
        if c.local_device == "cpu":
            options["num_gpu"] = 0
        body = dict(
            model=tag,
            messages=messages,
            stream=True,
            options=options,
            keep_alive=c.keep_alive,
            truncate=False,
        )
        if "thinking" in self.capabilities:
            body["think"] = think
        if schema:
            body["format"] = strict_schema(schema.model_json_schema())
        for attempt in range(c.local_retries + 1):
            if self.guard:
                self.guard(budget)
            start = time.perf_counter()
            first = None
            try:
                with lease(c), self.queue:
                    add("llm_wait_s", time.perf_counter() - start)
                    self.wait_seconds += time.perf_counter() - start
                    self.calls += 1
                    llm_request(self.provider)
                    with self.client.stream("POST", "chat", json=body) as response:
                        response.raise_for_status()
                        last = {}
                        for line in response.iter_lines():
                            last = json.loads(line)
                            if "error" in last:
                                raise LocalError("Ollama inference failed")
                            part = last["message"]["content"]
                            if part:
                                if first is None:
                                    first = time.perf_counter() - start
                                yield part
                        if not last.get("done") or last.get("done_reason") == "length":
                            raise ValueError("Ollama did not complete within the output budget")
                    n = last.get("eval_count", 0)
                    inputs = last.get("prompt_eval_count", 0)
                    self.tokens += n + inputs
                    event = dict(
                        model=tag,
                        schema=schema.__name__ if schema else "text",
                        seconds=time.perf_counter() - start,
                        first=first,
                        inputs=inputs,
                        outputs=n,
                        tokens_s=n * 1e9 / max(last.get("eval_duration", 0), 1),
                        vram=self.placement(),
                        load_s=last.get("load_duration", 0) / 1e9,
                        prompt_s=last.get("prompt_eval_duration", 0) / 1e9,
                        decode_s=last.get("eval_duration", 0) / 1e9,
                    )
                    self.events.append(event)
                    for field in ("load_s", "prompt_s", "decode_s", "inputs", "outputs"):
                        add("llm_" + field, event[field])
                    record(model_vram_mb=event["vram"] // 2**20)
                    log.info("%s", json.dumps(event))
                    if c.unload_interval and self.calls % c.unload_interval == 0:
                        log.info(
                            "Releasing %s after %d calls to bound host memory", tag, self.calls
                        )
                        self.unload()
                    if inputs + limit > c.context_window:
                        raise ValueError("Measured prompt exceeds reserved context")
                    return
            except (httpx.HTTPError, LocalError) as exc:
                if first is not None or attempt == c.local_retries:
                    raise LocalError(
                        f"Ollama chat failed ({type(exc).__name__}). Check model, GPU and server."
                    ) from None
                time.sleep(2**attempt)
                self.backoff_seconds += 2**attempt

    def chat(self, messages, **kwargs):
        return "".join(self.stream(messages, **kwargs))

    def generate(self, text, **kwargs):
        return self.chat([dict(role="user", content=text)], **kwargs)

    def reset_draft(self, drafted):
        if drafted and self.stream_callback:
            from .tracing import current

            if trace := current.get():
                trace.reset_draft()

    def ask(self, instruction, data, schema, flash=False, limit=None):
        final = schema.__name__ == "Answer"
        drafted = schema.__name__ in ("Answer", "Bundle")
        if self.cfg.adaptive and limit is None:
            cap = {
                "Plan": 384,
                "Verdict": 256,
                "Bridge": 64,
                "Verification": 64,
                "Analysis": 512,
            }.get(schema.__name__, self.cfg.output_tokens)
            limit = min(cap, self.cfg.output_tokens)
        for attempt in range(self.cfg.local_retries + 1):
            text = prompt(instruction, data)
            parts = []
            try:
                for piece in self.stream(
                    [dict(role="user", content=text)],
                    schema=schema,
                    limit=limit,
                    think=final and self.cfg.local_think,
                ):
                    parts.append(piece)
                    if drafted and self.stream_callback:
                        self.stream_callback(piece)
            except ValueError as exc:
                # Per-call caps are estimates: retry a cut-off reply once with the full budget.
                if (limit or self.cfg.output_tokens) < self.cfg.output_tokens and (
                    "output budget" in str(exc)
                ):
                    add("budget_retries")
                    self.reset_draft(drafted)
                    return self.ask(instruction, data, schema, flash, limit=self.cfg.output_tokens)
                raise
            try:
                value = schema.model_validate_json("".join(parts), strict=True)
                self.valid += 1
                return value
            except ValidationError:
                self.invalid += 1
                if attempt == self.cfg.local_retries:
                    raise ValueError(f"Invalid local {schema.__name__} output") from None
                self.reset_draft(drafted)
                instruction += " Return only valid JSON matching the required field types."


class Providers:
    def __init__(self, cfg, stream_callback=None):
        self.cfg = cfg
        self.queue = threading.BoundedSemaphore(cfg.local_concurrency)
        self.pool = {}
        self.callback = stream_callback
        self.provider = cfg.llm_provider
        self._guard = None
        self.last_provider = cfg.llm_provider

    @property
    def guard(self):
        return self._guard

    @guard.setter
    def guard(self, value):
        self._guard = value
        for llm in self.pool.values():
            llm.guard = value

    def for_task(self, name):
        return self.for_provider(self.cfg.provider_for(name), name)

    def for_provider(self, provider, name="primary"):
        if self.cfg.offline and provider not in LOCAL:
            raise LocalError(f"Offline mode blocks {provider} for {name}")
        if provider not in self.pool:
            if provider in LOCAL:
                llm = Ollama(self.cfg, provider, self.queue)
                llm.stream_callback = self.callback
            else:
                llm = {
                    "gemini": Gemini,
                    "openai": OpenAIModel,
                    "groq": GroqModel,
                    "nvidia": NvidiaModel,
                }[provider](self.cfg)
            llm.guard = self.guard
            self.pool[provider] = llm
        return self.pool[provider]

    def primary_ask(self, instruction, data, schema, **kwargs):
        """Use the primary model first. Retry availability failures with configured models."""
        from .gemini import GeminiDisabledError, ProviderConfigurationError, QuotaError
        from .performance import stats

        providers = dict.fromkeys([self.cfg.llm_provider, *self.cfg.llm_fallbacks])
        last = None
        for provider in providers:
            if self.cfg.offline and provider not in LOCAL:
                continue
            try:
                model = self.for_provider(provider)
                if hasattr(model, "fail_fast"):
                    model.fail_fast = True
                sent = data
                if provider in LOCAL and isinstance(data, dict) and data.get("evidence"):
                    # Cloud-sized prompts must be cut to fit a local fallback.
                    rows = list(data["evidence"])
                    limit = kwargs.get("limit") or self.cfg.output_tokens
                    while (
                        len(rows) > 1
                        and model.count(prompt(instruction, dict(data, evidence=rows))) + limit + 64
                        > self.cfg.context_window
                    ):
                        rows.pop()
                    sent = dict(data, evidence=rows)
                try:
                    value = model.ask(instruction, sent, schema, **kwargs)
                finally:
                    if hasattr(model, "fail_fast"):
                        model.fail_fast = False
                self.last_provider = provider
                if stage_name.get() == "generate":
                    record(answered_by=provider)
                return value
            except (
                ConnectionError,
                TimeoutError,
                QuotaError,
                ValueError,
                GeminiDisabledError,
                ProviderConfigurationError,
            ) as exc:
                last = exc
                add("llm_fallback_failures")
                if (perf := stats.get()) is not None:
                    perf.setdefault("llm_routing_failures", []).append(
                        dict(provider=provider, reason=type(exc).__name__)
                    )
                log.warning(
                    "LLM provider %s unavailable (%s); trying next if configured",
                    provider,
                    type(exc).__name__,
                )
        if last:
            raise last
        raise LocalError("No configured LLM is available in offline mode.")

    def ask(self, *args, **kwargs):
        return self.for_task("answer").ask(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.for_task("answer").generate(*args, **kwargs)

    def chat(self, *args, **kwargs):
        return self.for_task("answer").chat(*args, **kwargs)

    def stream(self, *args, **kwargs):
        return self.for_task("answer").stream(*args, **kwargs)

    def count(self, text):
        return self.for_provider(self.last_provider).count(text)

    def unload(self):
        for llm in self.pool.values():
            if isinstance(llm, Ollama):
                llm.unload()

    def __getattr__(self, name):
        if name in {"tokens", "calls", "wait_seconds", "backoff_seconds", "valid", "invalid"}:
            return sum(getattr(m, name, 0) for m in self.pool.values())
        raise AttributeError(name)

    def close(self):
        for m in self.pool.values():
            if hasattr(m, "db"):
                m.db.close()
            if m.client is not None:
                m.client.close()

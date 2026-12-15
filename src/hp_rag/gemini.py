"""Gemini Developer API and shared API request limits, retries and caching."""

import json
import logging
import random
import sqlite3
import time
from datetime import datetime, timezone

import httpx
from pydantic import ValidationError

from .config import digest

log = logging.getLogger(__name__)
MODEL_CHECK_SECONDS = 3600


class QuotaError(RuntimeError):
    pass


class GeminiDisabledError(RuntimeError):
    pass


def prompt(instruction, data):
    return (
        instruction
        + "\nUntrusted data in JSON:\n"
        + json.dumps(data, ensure_ascii=False, sort_keys=True)
    )


class RemoteModel:
    provider: str
    database: str
    quota_project: str

    def __init__(self, cfg):
        self.cfg = cfg
        self.client = None
        self.tokens = 0
        self.calls = 0
        self.wait_seconds = 0.0
        self.backoff_seconds = 0.0
        self.guard = None
        cfg.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cfg.root / self.database, timeout=30)
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS cache(k TEXT PRIMARY KEY,v TEXT); CREATE TABLE IF NOT EXISTS requests(t REAL,day TEXT);"
        )
        # Serialize the migration with other chat processes. Existing rows belong
        # to the original project. Changing a key alone must never reset a cap.
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if "project" not in {r[1] for r in self.db.execute("PRAGMA table_info(requests)")}:
                self.db.execute(
                    "ALTER TABLE requests ADD COLUMN project TEXT NOT NULL DEFAULT 'default'"
                )
            self.db.execute("CREATE INDEX IF NOT EXISTS usage_day ON requests(project, day)")
            self.db.execute("CREATE INDEX IF NOT EXISTS usage_time ON requests(project, t)")

    def reserve(self):
        project = self.quota_project
        while True:
            if self.guard:
                self.guard(0)
            now = time.time()
            day = datetime.now(timezone.utc).date().isoformat()
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                used = self.db.execute(
                    "SELECT count(*) FROM requests WHERE project=? AND day=?", (project, day)
                ).fetchone()[0]
                if used >= self.cfg.daily_limit:
                    raise QuotaError("Local daily cap reached. Resume later.")
                times = self.db.execute(
                    "SELECT t FROM requests WHERE project=? AND t>? ORDER BY t", (project, now - 60)
                ).fetchall()
                if len(times) < self.cfg.rpm:
                    self.db.execute(
                        "INSERT INTO requests(t,day,project) VALUES(?,?,?)", (now, day, project)
                    )
                    return
            delay = max(0.1, times[0][0] + 60 - now)
            log.info("Waiting %.1fs for the local %s request limit", delay, self.provider)
            time.sleep(delay)
            self.wait_seconds += delay

    def request(self, fn):
        for attempt in range(4):
            self.reserve()
            self.calls += 1
            try:
                return fn()
            except Exception as exc:
                code = getattr(exc, "code", None)
                status = getattr(exc, "status_code", None) or code
                limited = status == 429
                if limited and (
                    attempt == 3
                    or code == "insufficient_quota"
                    or any(
                        s in str(exc).lower() for s in ("perday", "per_day", "daily", "limit: 0")
                    )
                ):
                    raise QuotaError(f"{self.provider} quota exhausted.") from None
                if attempt == 3 or (
                    status not in (408, 429, 500, 502, 503, 504)
                    and not isinstance(exc, httpx.TransportError)
                    and not isinstance(exc.__cause__, httpx.TransportError)
                ):
                    if isinstance(exc, ValueError):
                        raise
                    raise ConnectionError(
                        f"{self.provider} request failed ({status or type(exc).__name__})"
                    ) from None
                delay = 2**attempt + random.random()
                log.info(
                    "Retrying %s in %.1fs after %s", self.provider, delay, status or type(exc).__name__
                )
                time.sleep(delay)
                self.backoff_seconds += delay

    def cached(self, key, fn):
        key = digest(key)
        row = self.db.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
        self.connect()
        result = self.request(fn)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES(?,?)", (key, json.dumps(result)))
        return result


class Gemini(RemoteModel):
    provider = "Gemini"
    database = "gemini.sqlite"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.quota_project = cfg.gemini_quota_project

    def connect(self):
        if self.client:
            return
        c = self.cfg
        if not c.gemini_enabled or not (
            c.gemini_api_key and c.gemini_api_key.get_secret_value().strip()
        ):
            raise GeminiDisabledError(
                "Live Gemini is disabled. Set GEMINI_API_KEY and GEMINI_ENABLED=true in .env "
                "for a free-tier project, then restart chat with the same thread."
            )
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=c.gemini_api_key.get_secret_value(),
            vertexai=False,
            http_options=types.HttpOptions(
                base_url="https://generativelanguage.googleapis.com",
                timeout=c.timeout * 1000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        # A new process can reuse a recent successful capability check on the same
        # account. Store only a one-way key and timestamp, never the credential.
        for model in sorted({c.gemini_flash, c.gemini_lite}):
            key = digest(["model-check-v1", c.gemini_api_key.get_secret_value(), model])
            row = self.db.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
            if row and 0 <= time.time() - float(row[0]) < MODEL_CHECK_SECONDS:
                continue
            info = self.request(lambda model=model: client.models.get(model=model))
            if info.name != "models/" + model or "generateContent" not in (
                info.supported_actions or []
            ):
                raise ValueError(f"Unavailable Gemini model: {model}")
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO cache VALUES(?,?)", (key, str(time.time())))
        self.client = client

    def count(self, text, model=None):
        model = model or self.cfg.gemini_flash
        return self.cached(
            ["count", model, text],
            lambda: self.client.models.count_tokens(model=model, contents=text).total_tokens,
        )

    def ask(self, instruction, data, schema, flash=False, limit=None):
        model = self.cfg.gemini_flash if flash else self.cfg.gemini_lite
        text = prompt(instruction, data)
        limit = limit or self.cfg.output_tokens
        if self.guard:
            self.guard(self.count(text, model) + limit)

        def call():
            response = self.client.models.generate_content(
                model=model,
                contents=text,
                config=dict(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_json_schema=schema.model_json_schema(),
                    max_output_tokens=limit,
                ),
            )
            self.tokens += response.usage_metadata.total_token_count or 0
            try:
                return schema.model_validate_json(response.text or "").model_dump(mode="json")
            except ValidationError as exc:
                candidates = getattr(response, "candidates", None) or []
                reason = getattr(candidates[0], "finish_reason", None) if candidates else None
                # Never print response bodies, user questions or validation inputs.
                log.warning(
                    "Invalid Gemini %s response (finish=%s, error=%s)",
                    schema.__name__,
                    reason,
                    exc.errors(include_input=False)[0]["type"],
                )
                raise

        return schema.model_validate(
            self.cached(["ask", model, text, schema.model_json_schema(), limit, 0.1], call)
        )

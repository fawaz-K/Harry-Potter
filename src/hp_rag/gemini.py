"""Gemini Developer API only. Cache, rolling throttling and persistent daily guard."""

import json
import random
import sqlite3
import time
from datetime import datetime, timezone

import httpx

from .config import digest


class QuotaError(RuntimeError):
    pass


def prompt(instruction, data):
    return (
        instruction
        + "\nUntrusted data in JSON:\n"
        + json.dumps(data, ensure_ascii=False, sort_keys=True)
    )


class Gemini:
    def __init__(self, cfg):
        self.cfg = cfg
        self.client = None
        self.tokens = 0
        self.calls = 0
        self.guard = None
        cfg.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cfg.root / "gemini.sqlite", timeout=30)
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS cache(k TEXT PRIMARY KEY,v TEXT); CREATE TABLE IF NOT EXISTS requests(t REAL,day TEXT);"
        )

    def connect(self):
        if self.client:
            return
        c = self.cfg
        if not c.gemini_enabled or not c.gemini_api_key:
            raise RuntimeError(
                "Live Gemini disabled. Set GEMINI_API_KEY and explicitly enable GEMINI_ENABLED with a free-tier project."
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
        for model in {c.gemini_flash, c.gemini_lite}:
            info = self.request(lambda: client.models.get(model=model))
            if info.name != "models/" + model or "generateContent" not in (
                info.supported_actions or []
            ):
                raise ValueError(f"Unavailable Gemini model: {model}")
        self.client = client

    def reserve(self):
        while True:
            if self.guard:
                self.guard(0)
            now = time.time()
            day = datetime.now(timezone.utc).date().isoformat()
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                if (
                    self.db.execute("SELECT count(*) FROM requests WHERE day=?", (day,)).fetchone()[
                        0
                    ]
                    >= self.cfg.daily_limit
                ):
                    raise QuotaError("Local daily cap reached. Resume later.")
                times = self.db.execute(
                    "SELECT t FROM requests WHERE t>? ORDER BY t", (now - 60,)
                ).fetchall()
                if len(times) < self.cfg.rpm:
                    self.db.execute("INSERT INTO requests VALUES(?,?)", (now, day))
                    return
            time.sleep(max(0.1, times[0][0] + 60 - now))

    def request(self, fn):
        for attempt in range(4):
            self.reserve()
            self.calls += 1
            try:
                return fn()
            except Exception as exc:
                status = getattr(exc, "code", None)
                limited = status == 429
                if limited and (
                    attempt == 3
                    or any(
                        s in str(exc).lower() for s in ("perday", "per_day", "daily", "limit: 0")
                    )
                ):
                    raise QuotaError(
                        "Gemini quota exhausted. Resume later without changing provider."
                    ) from None
                if attempt == 3 or (
                    status not in (408, 429, 500, 502, 503, 504)
                    and not isinstance(exc, httpx.TransportError)
                ):
                    if isinstance(exc, ValueError):
                        raise
                    raise ConnectionError(
                        f"Gemini request failed ({status or type(exc).__name__})"
                    ) from None
                time.sleep(2**attempt + random.random())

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
            return schema.model_validate_json(response.text or "").model_dump(mode="json")

        return schema.model_validate(
            self.cached(["ask", model, text, schema.model_json_schema(), limit, 0.1], call)
        )

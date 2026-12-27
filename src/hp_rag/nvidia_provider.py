"""NVIDIA hosted Nemotron chat completions, with validated JSON responses."""

import json
import logging
from functools import cached_property

from pydantic import ValidationError

from .config import digest
from .gemini import ProviderConfigurationError, RemoteModel, prompt
from .openai_provider import strict_schema

log = logging.getLogger(__name__)


class NvidiaModel(RemoteModel):
    provider = "NVIDIA"
    database = "nvidia.sqlite"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.quota_project = cfg.nvidia_quota_project

    @cached_property
    def api_key(self):
        key = self.cfg.nvidia_api_key
        if not key or not key.get_secret_value().strip():
            raise ProviderConfigurationError("Set NVIDIA_API_KEY to use NVIDIA.")
        return key.get_secret_value().strip()

    def connect(self):
        if self.cfg.offline:
            raise ConnectionError("Offline mode blocks NVIDIA")
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.cfg.nvidia_base_url,
                timeout=self.cfg.timeout,
                max_retries=0,
            )

    def count(self, text):
        return 32 + (len(text.encode("utf-8")) + 2) // 3

    def options(self):
        return {"extra_body": {"reasoning_effort": self.cfg.nvidia_reasoning_effort}}

    def ask(self, instruction, data, schema, flash=False, limit=None):
        self.connect()
        model = self.cfg.nvidia_model
        limit = limit or self.cfg.output_tokens
        schema_json = schema.model_json_schema()
        wire_schema = strict_schema(schema.model_json_schema())
        text = prompt(instruction, data)
        system = "Return JSON matching this schema:\n" + json.dumps(schema_json)
        if self.guard:
            self.guard(self.count(system + text) + limit)

        for attempt in range(self.cfg.retries + 1):
            def call():
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[dict(role="system", content=system), dict(role="user", content=text)],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": schema.__name__, "schema": wire_schema},
                    },
                    max_tokens=limit,
                    **self.options(),
                )
                if response.usage:
                    self.tokens += response.usage.total_tokens
                if not response.choices or response.choices[0].finish_reason != "stop":
                    raise ValueError("NVIDIA returned an incomplete response.")
                # Only message.content is used. reasoning_content is never returned.
                return schema.model_validate_json(response.choices[0].message.content or "").model_dump(
                    mode="json"
                )

            try:
                key = ["ask-v1", digest(self.api_key), model, self.cfg.nvidia_reasoning_effort,
                       text, schema_json, limit, attempt]
                return schema.model_validate(self.cached(key, call))
            except ValidationError:
                log.warning("Invalid NVIDIA %s response (attempt %d)", schema.__name__, attempt + 1)
                if attempt == self.cfg.retries:
                    raise ValueError(f"Invalid NVIDIA {schema.__name__} response") from None
                text += "\nReturn only valid JSON matching the schema."

    def stream(self, messages, *, system="", limit=None):
        self.connect()
        limit = limit or self.cfg.output_tokens
        if self.guard:
            self.guard(self.count(system + json.dumps(messages)) + limit)
        if system:
            messages = [dict(role="system", content=system), *messages]
        stream = self.request(
            lambda: self.client.chat.completions.create(
                model=self.cfg.nvidia_model, messages=messages, max_tokens=limit,
                stream=True, **self.options(),
            )
        )
        try:
            for packet in stream:
                if packet.choices and packet.choices[0].delta.content:
                    yield packet.choices[0].delta.content
        except Exception:
            raise ConnectionError("NVIDIA stream failed") from None
        finally:
            stream.close()

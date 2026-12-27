"""Groq chat completions using the existing OpenAI client and request limits."""

import json
import logging
from functools import cached_property

from pydantic import ValidationError

from .config import digest
from .gemini import ProviderConfigurationError, RemoteModel, prompt
from .openai_provider import strict_schema

log = logging.getLogger(__name__)


class GroqModel(RemoteModel):
    provider = "Groq"
    database = "groq.sqlite"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.quota_project = cfg.groq_quota_project

    @cached_property
    def api_key(self):
        key = self.cfg.groq_api_key
        if not key or not key.get_secret_value().strip():
            raise ProviderConfigurationError("Set GROQ_API_KEY to use Groq.")
        return key.get_secret_value()

    def connect(self):
        if self.cfg.offline:
            raise ConnectionError("Offline mode blocks Groq")
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.groq.com/openai/v1",
                timeout=self.cfg.timeout,
                max_retries=0,
            )

    def count(self, text):
        # Conservative local estimate for the pipeline's token budget.
        return 32 + (len(text.encode("utf-8")) + 2) // 3

    def request(self, fn, **kwargs):
        try:
            return super().request(fn, **kwargs)
        except ConnectionError as exc:
            log.warning("%s", exc)
            raise

    def options(self):
        if self.cfg.groq_model.startswith("openai/gpt-oss-"):
            return {"extra_body": {"include_reasoning": False, "reasoning_effort": "low"}}
        return {}

    def ask(self, instruction, data, schema, flash=False, limit=None):
        self.connect()
        model = self.cfg.groq_model
        limit = limit or self.cfg.output_tokens
        oss = model.startswith("openai/gpt-oss-")
        if oss:
            # Reasoning tokens also count against the completion budget.
            limit = max(limit, 512)
        schema_json = schema.model_json_schema()
        wire_schema = strict_schema(schema.model_json_schema())

        def simplify(node):
            if isinstance(node, dict):
                for key in ("title", "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems", "pattern"):
                    if not isinstance(node.get(key), (dict, list)):
                        node.pop(key, None)
                for value in node.values():
                    simplify(value)
            elif isinstance(node, list):
                for value in node:
                    simplify(value)

        simplify(wire_schema)
        text = prompt(instruction, data)
        system = "Return a JSON object matching this schema:\n" + json.dumps(schema_json)
        if self.guard:
            self.guard(self.count(system + text) + limit)

        for attempt in range(self.cfg.retries + 1):
            def call():
                arguments = dict(
                    model=model,
                    messages=[dict(role="system", content=system), dict(role="user", content=text)],
                    response_format=(
                        {"type": "json_schema", "json_schema": {
                            "name": schema.__name__, "strict": True, "schema": wire_schema
                        }} if oss else {"type": "json_object"}
                    ),
                    max_completion_tokens=limit,
                    temperature=0.1,
                    **self.options(),
                )
                try:
                    response = self.client.chat.completions.create(**arguments)
                except Exception as exc:
                    body = getattr(exc, "body", None)
                    body = body.get("error", body) if isinstance(body, dict) else {}
                    code = body.get("code") if isinstance(body, dict) else None
                    if not oss or getattr(exc, "status_code", None) != 400 or code != "json_validate_failed":
                        raise
                    # Groq can reject a generated schema response. Retry in JSON
                    # object mode and still validate locally, counting the request.
                    log.warning("Groq schema generation failed; retrying in JSON object mode")
                    arguments["response_format"] = {"type": "json_object"}
                    response = self.request(lambda: self.client.chat.completions.create(**arguments))
                if response.usage:
                    self.tokens += response.usage.total_tokens
                if not response.choices or response.choices[0].finish_reason != "stop":
                    raise ValueError("Groq returned an incomplete response.")
                return schema.model_validate_json(response.choices[0].message.content or "").model_dump(
                    mode="json"
                )

            try:
                key = ["ask-v1", digest(self.api_key), model, text, schema_json, limit, attempt]
                return schema.model_validate(self.cached(key, call))
            except ValidationError:
                log.warning("Invalid Groq %s response (attempt %d)", schema.__name__, attempt + 1)
                if attempt == self.cfg.retries:
                    raise ValueError(f"Invalid Groq {schema.__name__} response") from None
                text += "\nReturn only a valid JSON object matching the schema."

    def stream(self, messages, *, system="", limit=None):
        self.connect()
        limit = limit or self.cfg.output_tokens
        if self.guard:
            self.guard(self.count(system + json.dumps(messages)) + limit)
        if system:
            messages = [dict(role="system", content=system), *messages]
        stream = self.request(
            lambda: self.client.chat.completions.create(
                model=self.cfg.groq_model,
                messages=messages,
                max_completion_tokens=limit,
                temperature=0.1,
                stream=True,
                **self.options(),
            )
        )
        try:
            for packet in stream:
                if packet.choices and packet.choices[0].delta.content:
                    yield packet.choices[0].delta.content
        except Exception:
            raise ConnectionError("Groq stream failed") from None
        finally:
            stream.close()

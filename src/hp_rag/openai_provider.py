"""OpenAI Responses API adapter for the same validated outputs as Gemini."""

import logging
from functools import cached_property

from pydantic import ValidationError

from .config import digest
from .gemini import ProviderConfigurationError, RemoteModel, prompt

log = logging.getLogger(__name__)


def strict_schema(node):
    """Make Pydantic defaults optional locally and fields required on the wire."""
    node.pop("default", None)
    if node.get("type") == "object":
        node["additionalProperties"] = False
        node["required"] = list(node.get("properties", {}))
    for key in ("properties", "$defs"):
        for child in node.get(key, {}).values():
            strict_schema(child)
    for child in node.get("anyOf", []):
        strict_schema(child)
    if "items" in node:
        strict_schema(node["items"])
    return node


class OpenAIModel(RemoteModel):
    provider = "OpenAI"
    database = "openai.sqlite"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.quota_project = cfg.openai_quota_project

    @cached_property
    def api_key(self):
        key = self.cfg.openai_api_key
        if not key or not key.get_secret_value().strip():
            raise ProviderConfigurationError("Set OPENAI_API_KEY when LLM_PROVIDER=openai.")
        return key.get_secret_value()

    @cached_property
    def tokenizer(self):
        import tiktoken

        try:
            return tiktoken.encoding_for_model(self.cfg.openai_model)
        except KeyError:
            return tiktoken.get_encoding("o200k_base")

    def connect(self):
        if self.cfg.offline:
            raise ConnectionError("Offline mode blocks OpenAI")
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.openai.com/v1",
                timeout=self.cfg.timeout,
                max_retries=0,
            )

    def count(self, text):
        return len(self.tokenizer.encode_ordinary(text))

    def ask(self, instruction, data, schema, flash=False, limit=None):
        model = self.cfg.openai_model
        text = prompt(instruction, data)
        limit = limit or self.cfg.output_tokens
        schema_json = strict_schema(schema.model_json_schema())
        account = digest(self.api_key)
        if self.guard:
            self.guard(self.count(text + str(schema_json)) + limit)

        def call():
            response = self.client.responses.create(
                model=model,
                input=text,
                text=dict(
                    format=dict(
                        name=schema.__name__, type="json_schema", schema=schema_json, strict=True
                    )
                ),
                max_output_tokens=limit,
                store=False,
            )
            if response.usage:
                self.tokens += response.usage.total_tokens
            if response.status != "completed" or not response.output_text:
                raise ValueError("OpenAI returned an incomplete response or refused the request.")
            try:
                return schema.model_validate_json(response.output_text).model_dump(mode="json")
            except ValidationError as exc:
                log.warning(
                    "Invalid OpenAI %s response (error=%s)",
                    schema.__name__,
                    exc.errors(include_input=False)[0]["type"],
                )
                raise

        key = ["ask-v1", account, model, text, schema_json, limit]
        return schema.model_validate(self.cached(key, call))

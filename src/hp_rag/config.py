"""Environment configuration. Only public settings go into run manifests."""

import hashlib
import json
from pathlib import Path

from pydantic import Field, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

COLLECTIONS = dict(
    A="hp_recursive", B="hp_semantic", C="hp_semantic_contextual", D="hp_recursive_contextual"
)


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    root: Path = Path("data")
    qdrant_url: str = "http://127.0.0.1:6333"
    gemini_enabled: bool = False
    gemini_api_key: SecretStr | None = Field(default=None, exclude=True)
    gemini_flash: str = "gemini-3.5-flash"
    gemini_lite: str = "gemini-3.1-flash-lite"
    rpm: PositiveInt = 5
    daily_limit: PositiveInt = 100
    timeout: PositiveInt = 60
    embed_model: str = "BAAI/bge-m3"
    embed_revision: str = "5617a9f61b028005a4858fdac845db406aefb181"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_revision: str = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    device: str = "cpu"
    seed: int = 42
    batch: PositiveInt = 8
    max_length: PositiveInt = 1024
    parent: PositiveInt = 1500
    child: PositiveInt = 400
    parent_overlap: int = Field(150, ge=0)
    child_overlap: int = Field(60, ge=0)
    similarity: float = Field(0.55, ge=-1, le=1)
    min_fraction: float = Field(0.6, gt=0, le=1)
    concurrency: PositiveInt = 4
    context_window: PositiveInt = 16384
    output_tokens: PositiveInt = 1024
    retries: int = Field(2, ge=0, le=2)
    hops: PositiveInt = 3
    tool_calls: PositiveInt = 40
    seconds: PositiveInt = 300
    token_limit: PositiveInt = 64000
    recent_turns: PositiveInt = 4
    history_limit: PositiveInt = 2048
    cluster_size: int = Field(8, ge=2)
    depth: PositiveInt = 4
    graph_depth: PositiveInt = 2

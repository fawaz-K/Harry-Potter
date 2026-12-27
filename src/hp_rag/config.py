"""Environment configuration. Only public settings go into run manifests."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, PositiveInt, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

COLLECTION = "hp_semantic"
Provider = Literal["gemini", "openai", "groq", "nvidia", "ollama", "qwen"]
Task = Literal[
    "analysis",
    "rewrite",
    "decompose",
    "routing",
    "enrichment",
    "raptor",
    "extraction",
    "community",
    "answer",
    "evaluation",
]
LOCAL = {"ollama", "qwen"}
Profile = Literal["accuracy", "balanced", "fast", "benchmark"]


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)
    root: Path = Path("data")
    qdrant_url: str = "http://127.0.0.1:6333"
    llm_provider: Provider = "groq"
    pipeline_mode: Literal["optimized", "legacy"] = "optimized"
    llm_fallbacks: list[Provider] = Field(default_factory=lambda: ["nvidia", "gemini", "ollama"])
    colbert_enabled: bool = False
    offline: bool = False
    task_providers: dict[Task, Provider] = {}
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:latest"
    qwen_model: str = "qwen3.5:4b-q4_K_M"
    local_context: int = Field(4096, ge=1024)
    local_timeout: PositiveInt = 180
    local_concurrency: PositiveInt = 1
    unload_interval: int = Field(40, ge=0)
    local_retries: int = Field(1, ge=0, le=3)
    local_temperature: float = Field(0.0, ge=0, le=2)
    local_think: bool = False
    local_device: Literal["auto", "cpu", "gpu"] = "auto"
    allow_cpu_fallback: bool = True
    keep_alive: str = "10m"
    embed_device: str | None = None
    rerank_device: str | None = None
    release_models: bool = False
    raptor_enabled: bool = False
    graph_enabled: bool = False
    strategy: Literal["auto", "enabled"] = "auto"
    index_sample: int = Field(0, ge=0)
    cluster_method: Literal["seed", "centroid"] = "seed"
    cluster_threshold: float = Field(0.35, ge=-1, le=1)
    cluster_size: int = Field(4, ge=2, le=20)
    tree_depth: PositiveInt = 4
    tree_stop: PositiveInt = 1
    tree_search: Literal["collapsed", "per_level"] = "per_level"
    summary_tokens: PositiveInt = 160
    graph_hops: int = Field(2, ge=1, le=4)
    auxiliary_k: PositiveInt = 8
    enrichment: bool = False
    performance_profile: Profile = "accuracy"
    embed_fp16: bool = False
    rerank_fp16: bool = False
    rerank_batch: PositiveInt | None = None
    gpu_policy: Literal["exclusive", "shared"] = "exclusive"
    gpu_reserve_mb: PositiveInt = 512
    ram_reserve_mb: PositiveInt = 1536
    commit_reserve_mb: PositiveInt = 3072
    warm_worker: bool = False
    persistent_cache: bool = True
    cache_limit: PositiveInt = 20000
    candidate_limit: int | None = Field(None, ge=5, le=100)
    confidence_floor: float = Field(0.75, ge=0, le=1)
    confidence_gap: float = Field(0.04, ge=0, le=1)
    parallel_search: bool = True
    compact_extraction: bool = False
    priority_queue: bool = True
    workload: Literal["interactive", "evaluation", "index"] = "interactive"
    cold_vectors: bool = False
    vector_storage: Literal["fp32", "colbert16", "fp16"] = "fp32"
    colbert_pool: int = Field(0, ge=0, le=1000)
    query_cache_mb: int = Field(256, ge=0)
    score_cache_mb: int = Field(256, ge=0)
    result_cache_mb: int = Field(128, ge=0)
    retain_checkpoints: PositiveInt = 20
    compress_auxiliary: bool = True
    verify_claims: bool = True
    qdrant_storage: Path = Path(".runtime/local/storage/collections")

    @property
    def adaptive(self):
        return self.performance_profile in ("balanced", "fast")

    def provider_for(self, task):
        return self.task_providers.get(task, self.llm_provider)

    @property
    def local(self):
        providers = {self.llm_provider, *self.llm_fallbacks}
        if self.pipeline_mode == "legacy" or self.workload == "index":
            providers.update(self.task_providers.values())
        return bool(providers & LOCAL)

    @model_validator(mode="after")
    def validate_resources(self):
        if 0 < self.colbert_pool < 30:
            raise ValueError("COLBERT_POOL needs at least 30 candidates or zero for full search")
        if self.performance_profile == "benchmark" and self.workload != "index":
            self.cold_vectors = True
            self.persistent_cache = False
        if self.summary_tokens >= self.context_window or (
            self.local and self.summary_tokens >= self.local_context
        ):
            raise ValueError("SUMMARY_TOKENS must leave space for source text")
        # Choosing a local model must never send text to a cloud fallback.
        if self.llm_provider in LOCAL:
            self.llm_fallbacks = [p for p in self.llm_fallbacks if p in LOCAL]
        if self.local:
            if "release_models" not in self.model_fields_set:
                self.release_models = True
            self.context_window = min(self.context_window, self.local_context)
            if self.output_tokens >= self.context_window:
                raise ValueError("OUTPUT_TOKENS must leave space for the local prompt")
            if self.local_device != "cpu" and any(
                (d or self.device).startswith("cuda")
                for d in (self.embed_device, self.rerank_device)
            ):
                self.release_models = True
        return self

    gemini_enabled: bool = False
    gemini_api_key: SecretStr | None = Field(default=None, exclude=True)
    # A local project label, unchanged when rotating keys within the same project.
    gemini_quota_project: str = Field(default="default", pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$")
    gemini_flash: str = "gemini-3.5-flash"
    gemini_lite: str = "gemini-3.1-flash-lite"
    openai_api_key: SecretStr | None = Field(default=None, exclude=True)
    openai_quota_project: str = Field(default="default", pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$")
    openai_model: str = "gpt-4.1-mini"
    groq_api_key: SecretStr | None = Field(default=None, exclude=True)
    groq_model: str = "openai/gpt-oss-20b"
    groq_quota_project: str = Field(default="default", pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$")
    nvidia_api_key: SecretStr | None = Field(default=None, exclude=True)
    nvidia_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_reasoning_effort: Literal["none", "low", "high"] = "none"
    nvidia_quota_project: str = Field(default="default", pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$")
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
    # Prompt budget for cloud models when a local fallback clamps context_window.
    cloud_context: PositiveInt = 6144
    output_tokens: PositiveInt = 1024
    series_output_tokens: PositiveInt = 4096
    retries: int = Field(2, ge=0, le=2)
    hops: PositiveInt = 3
    tool_calls: PositiveInt = 40
    seconds: PositiveInt = 300
    token_limit: PositiveInt = 64000
    recent_turns: PositiveInt = 4
    history_limit: PositiveInt = 2048

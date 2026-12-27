"""Launch the FP16 dashboard with offline Qwen, free Colab handoff or opt-in Gemini."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify imports and settings only")
    parser.add_argument("--port", type=int, default=8791)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--colab", action="store_true", help="Start in local retrieval-only mode")
    profiles.add_argument(
        "--gemini",
        action="store_true",
        help="Use Gemini for online queries with the published Qwen indexes",
    )
    parser.add_argument("--fp32", action="store_true", help="Use CPU FP32 for a baseline")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    device = "cpu" if args.fp32 else "cuda"
    os.environ.update(
        LLM_PROVIDER="qwen",
        OFFLINE="true",
        TASK_PROVIDERS="{}",
        HF_HUB_OFFLINE="1",
        EMBED_DEVICE=device,
        RERANK_DEVICE=device,
        EMBED_FP16=str(not args.fp32),
        RERANK_FP16=str(not args.fp32),
        ALLOW_CPU_FALLBACK="false",
        GPU_POLICY="exclusive",
        RELEASE_MODELS="true",
        WARM_WORKER="false",
        BATCH="2",
        RERANK_BATCH="2",
        VECTOR_STORAGE="fp32",
        COLBERT_POOL="0",
        PERFORMANCE_PROFILE="accuracy",
        PERSISTENT_CACHE="false",
        COLD_VECTORS="true",
        RAPTOR_ENABLED="false",
        GRAPH_ENABLED="false",
        INDEX_SAMPLE="0",
        QDRANT_URL="http://127.0.0.1:6333",
        # Passages must not reach a provider this launcher was not asked for.
        LLM_FALLBACKS='["ollama"]',
    )
    if args.gemini:
        # Preserve the model identities used to publish the local indexes.
        os.environ.update(
            LLM_PROVIDER="gemini",
            OFFLINE="false",
            TASK_PROVIDERS=json.dumps(
                dict.fromkeys(("raptor", "extraction", "community", "enrichment"), "qwen")
            ),
            RAPTOR_ENABLED="true",
            GRAPH_ENABLED="true",
        )
    if args.colab:
        os.environ.update(RAPTOR_ENABLED="true", GRAPH_ENABLED="true")
    import uvicorn

    from hp_rag.web import Settings, app

    cfg = Settings()
    app.state.colab_default = args.colab
    if args.gemini and not (
        cfg.gemini_enabled and cfg.gemini_api_key and cfg.gemini_api_key.get_secret_value().strip()
    ):
        raise SystemExit("Set GEMINI_ENABLED=true and GEMINI_API_KEY in .env.")
    if not Path("web/dist/index.html").is_file():
        raise SystemExit("Build the dashboard first.")
    print(
        "BGE",
        cfg.embed_device,
        "FP16",
        cfg.embed_fp16,
        "Reranker",
        cfg.rerank_device,
        "FP16",
        cfg.rerank_fp16,
        "Storage",
        cfg.vector_storage,
        "Provider",
        "colab" if args.colab else cfg.llm_provider,
    )
    if args.check:
        return
    for process in psutil.process_iter(["name", "cmdline"]):
        if not (process.info["name"] or "").lower().startswith(("python", "hp-rag")):
            continue
        cmd = process.info["cmdline"] or []
        if any(Path(arg).name.lower() in {"resume_graph.py", "index_local.py"} for arg in cmd) or (
            "index" in cmd and any("hp_rag" in arg or "hp-rag" in arg for arg in cmd)
        ):
            raise SystemExit("Indexing is active. Wait for completion before testing.")
    if not args.fp32:
        # Keep torch and its CUDA context out of the long-lived web parent.
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)",
            ]
        )
        if probe.returncode:
            raise SystemExit("CUDA unavailable. Use the project's .venv-gpu interpreter.")
    # Windows can time out before a closed port reports connection refused.
    # Delegate listener detection and readiness to one startup routine.
    startup = subprocess.run(
        ["powershell.exe", "-NoProfile", "-File", "scripts/start-local.ps1", "-ReuseExisting"]
    )
    if startup.returncode:
        raise SystemExit("Qdrant startup failed. See the PowerShell error above.")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()

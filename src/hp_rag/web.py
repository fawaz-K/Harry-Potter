"""Loopback dashboard and POST event stream over the existing text API."""

import asyncio
import json
import logging
import multiprocessing
import threading
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .api import open_assistant
from .colab import prepare
from .config import LOCAL, Profile, Provider, Settings
from .tracing import Trace

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
# A single local model workload at a time, including after browser disconnects.
worker = threading.Lock()


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    conversation_id: UUID
    question: str = Field(min_length=1, max_length=4000)
    provider: Provider | Literal["colab"]
    performance_profile: Profile | None = None
    strategy: Literal["auto", "hybrid", "raptor", "graph", "both"] = "auto"


class Speech(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    # Caps what one click can take from the ElevenLabs quota.
    text: str = Field(min_length=1, max_length=5000)


# ElevenLabs premade voice "George"; free-tier keys cannot use library voices.
VOICE = "JBFqnCBsd6RMkjVDRZzb"


# Caps the size of one recorded question.
MAX_AUDIO = 5_000_000


def speech_enabled(cfg):
    return bool(cfg.elevenlabs_api_key and not cfg.offline)


def profiles(cfg):
    models = dict(
        qwen=cfg.qwen_model,
        ollama=cfg.ollama_model,
        gemini=cfg.gemini_lite,
        openai=cfg.openai_model,
        groq=cfg.groq_model,
        nvidia=cfg.nvidia_model,
    )
    return {
        "colab": dict(model="Qwen 3.5 9B", enabled=True),
        **{
            key: dict(
                model=model,
                enabled=key in LOCAL
                or (
                    not cfg.offline
                    and bool(
                        cfg.gemini_enabled and cfg.gemini_api_key
                        if key == "gemini"
                        else cfg.groq_api_key if key == "groq"
                        else cfg.nvidia_api_key if key == "nvidia" else cfg.openai_api_key
                    )
                ),
            )
            for key, model in models.items()
        },
    }


@app.get("/api/storage")
def storage_report():
    from .maintenance import usage

    return usage(Settings())


@app.get("/api/config")
def config():
    cfg = Settings()
    return dict(
        profiles=profiles(cfg),
        performance_profile=cfg.performance_profile,
        default="colab"
        if getattr(app.state, "colab_default", False)
        else cfg.llm_provider,
        raptor=cfg.raptor_enabled,
        graph=cfg.graph_enabled,
        sample=cfg.index_sample,
        overrides=cfg.task_providers,
        speech=speech_enabled(cfg),
    )


def settings(turn):
    base = Settings()
    if not profiles(base)[turn.provider]["enabled"]:
        raise HTTPException(400, "This provider is disabled. Check .env and offline mode.")
    options = dict(strategy="auto")
    if turn.performance_profile:
        options["performance_profile"] = turn.performance_profile
    if turn.provider == "colab":
        options.update(offline=True, llm_provider="qwen", task_providers={}, release_models=True)
    elif turn.provider != base.llm_provider:
        options.update(
            llm_provider=turn.provider,
            task_providers={**base.task_providers, "answer": turn.provider},
        )
    if turn.strategy != "auto":
        options.update(
            strategy="enabled",
            raptor_enabled=turn.strategy in ("raptor", "both"),
            graph_enabled=turn.strategy in ("graph", "both"),
        )
    if "task_providers" in options and turn.provider != "colab":
        # Retain the server's indexing profiles for configured auxiliary branches.
        tasks = []
        if base.raptor_enabled and options.get("raptor_enabled", True):
            tasks.append("raptor")
        if base.graph_enabled and options.get("graph_enabled", True):
            tasks.extend(["extraction", "community"])
        if tasks and base.enrichment:
            tasks.append("enrichment")
        options["task_providers"].update({task: base.provider_for(task) for task in tasks})
    cfg = Settings(**options)
    # BaseSettings merges nested dicts with .env even if passed an empty mapping.
    if turn.provider == "colab":
        cfg.task_providers = {}
    return cfg


def run_turn(turn, cfg, emit, request_id, started):
    thread = str(turn.conversation_id)
    trace = Trace(request_id, thread, emit, turn.provider, profiles(cfg)[turn.provider]["model"])
    with trace.bind():
        trace.starts.update(pipeline=started, question=started)
        trace.seen.add("question")
        try:
            if turn.provider == "colab":
                evidence = prepare(cfg, turn.question)
                result = dict(
                    answer=f"Ready for Colab with {len(evidence)} excerpts.",
                    verified=False,
                    sources=[],
                    evidence=[],
                    insufficient_evidence=False,
                )
            else:
                with open_assistant(cfg, stream_callback=trace.token) as assistant:
                    trace.stop("question", index=assistant.name)
                    result = assistant.ask(
                        turn.question, thread="web-" + thread, include_evidence=True
                    )
                    result.pop("thread")
        except Exception as exc:
            label = next(reversed(trace.starts))
            logging.getLogger(__name__).warning(
                "Workflow failed at %s (%s)", label, type(exc).__name__
            )
            message = "Check the local services, corpus and published index."
            if str(exc).startswith(("No compatible graph index.", "No compatible raptor index.")):
                message = "No matching auxiliary index. Check the sample size and indexing profiles or choose hybrid."
            elif turn.provider == "colab":
                message = "Check your book filters, local models and index. Try Hybrid only."
            elif label != "question":
                message = "Check the provider, model and local service availability."
            result = dict(
                failure=type(exc).__name__,
                failure_stage=label,
                answer=f"Could not complete {label}. {message}",
            )
        trace.finish(result)


def child_turn(turn, cfg, pipe, request_id, started):
    # Concurrent Qdrant workers share the same pipe.
    lock = threading.Lock()

    def emit(event):
        with lock:
            pipe.send(event)

    with pipe:
        run_turn(turn, cfg, emit, request_id, started)


def isolated_turn(turn, cfg, emit, request_id, started):
    """Release native model allocations at the end of each web turn."""
    if cfg.warm_worker and cfg.performance_profile != "benchmark":
        return run_turn(turn, cfg, emit, request_id, started)
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=child_turn, args=(turn, cfg, writer, request_id, started))
    with reader, writer:
        process.start()
        writer.close()
        try:
            while True:
                emit(reader.recv())
        except EOFError:
            pass
        finally:
            process.join()
            process.close()


def dispatch(turn, cfg, submit):
    request_id = str(uuid4())
    trace = Trace(
        request_id,
        str(turn.conversation_id),
        submit,
        turn.provider,
        profiles(cfg)[turn.provider]["model"],
    )
    trace.start("pipeline", **trace.profile)
    trace.start("question", question=turn.question, strategy=turn.strategy)
    final = None

    def forward(event):
        nonlocal final
        node = event["stage"]
        if node == "pipeline":
            final = event
            return
        trace.seen.add(node)
        if event["event"] == "stage_started":
            trace.starts[node] = perf_counter()
        elif event["status"] != "running":
            trace.starts.pop(node, None)
        submit(event)

    try:
        isolated_turn(turn, cfg, forward, request_id, trace.starts["pipeline"])
    except Exception as exc:
        logging.getLogger(__name__).warning("Worker failed (%s)", type(exc).__name__)
    if final:
        submit(final)
    else:
        trace.finish(
            dict(
                failure="WorkerError",
                failure_stage=next(reversed(trace.starts)),
                answer="The local worker stopped unexpectedly. Check available memory and server logs.",
            )
        )


@app.post("/api/chat")
async def chat(turn: Turn, request: Request):
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Use the local dashboard.")
    cfg = settings(turn)
    if not worker.acquire(blocking=False):
        raise HTTPException(409, "The local assistant is busy. Retry after the current turn.")
    loop = asyncio.get_running_loop()
    events = asyncio.Queue()

    def submit(event):
        loop.call_soon_threadsafe(events.put_nowait, event)

    def run():
        try:
            dispatch(turn, cfg, submit)
        finally:
            worker.release()
            submit(None)

    threading.Thread(target=run, daemon=True).start()

    async def stream():
        while True:
            try:
                event = await asyncio.wait_for(events.get(), timeout=15)
            except TimeoutError:
                yield ": keepalive\n\n"
                continue
            if event is None:
                return
            yield "data: " + json.dumps(event, allow_nan=False) + "\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def voice_settings(request):
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Use the local dashboard.")
    cfg = Settings()
    if not speech_enabled(cfg):
        raise HTTPException(400, "Voice is off. Check the ElevenLabs key and offline mode.")
    return cfg


def elevenlabs(cfg, path, **body):
    try:
        reply = httpx.post(
            "https://api.elevenlabs.io/v1/" + path,
            headers={"xi-api-key": cfg.elevenlabs_api_key.get_secret_value()},
            timeout=cfg.timeout,
            **body,
        )
        reply.raise_for_status()
    except httpx.HTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        logging.getLogger(__name__).warning("Voice failed (%s %s)", type(exc).__name__, status)
        raise HTTPException(
            502,
            {
                401: "ElevenLabs rejected the key or the quota is used up.",
                429: "ElevenLabs is rate limiting. Retry shortly.",
            }.get(status, "ElevenLabs is unavailable."),
        ) from None
    return reply


@app.post("/api/speech")
def speech(body: Speech, request: Request):
    reply = elevenlabs(
        voice_settings(request),
        "text-to-speech/" + VOICE,
        json={"text": body.text, "model_id": "eleven_flash_v2_5"},
    )
    return Response(reply.content, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/transcribe")
async def transcribe(request: Request):
    """Turn one recorded question, sent as the raw request body, into text."""
    cfg = voice_settings(request)
    kind = request.headers.get("content-type", "")
    if not kind.startswith("audio/"):
        raise HTTPException(415, "Send a recording.")
    audio = bytearray()
    async for chunk in request.stream():
        audio += chunk
        if len(audio) > MAX_AUDIO:
            raise HTTPException(413, "The recording is too long.")
    if not audio:
        raise HTTPException(400, "The recording is empty.")
    reply = await asyncio.to_thread(
        elevenlabs,
        cfg,
        "speech-to-text",
        data={"model_id": "scribe_v2", "tag_audio_events": "false"},
        files={"file": ("question", bytes(audio), kind)},
    )
    return {"text": reply.json()["text"].strip()}


dist = Path("web/dist")
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True))

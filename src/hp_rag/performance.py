"""Process coordination and per-turn measurements. No service or GPU import at startup."""

import ctypes
import logging
import os
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from contextvars import ContextVar

import psutil

log = logging.getLogger(__name__)
stats = ContextVar("performance", default=None)
_held = ContextVar("resource_lease", default=False)
stage_name = ContextVar("measurement_stage", default="unknown")


def llm_request(provider):
    data = stats.get()
    if data is not None:
        events = data.setdefault("llm_requests", [])
        events.append(dict(stage=stage_name.get(), provider=provider))
        add("llm_calls")


def record(**values):
    data = stats.get()
    if data is not None:
        data.update(values)


def add(key, value=1):
    data = stats.get()
    if data is not None:
        data[key] = data.get(key, 0) + value


@contextmanager
def timed(key):
    start = time.perf_counter()
    try:
        yield
    finally:
        add(key, time.perf_counter() - start)


def memory():
    info = dict(
        ram_free_mb=psutil.virtual_memory().available // 2**20,
        rss_mb=psutil.Process().memory_info().rss // 2**20,
    )
    if os.name == "nt":
        # MEMORYSTATUSEX: length and load (DWORDs), then seven 64-bit byte counters.
        buf = (ctypes.c_uint64 * 8)()
        buf[0] = ctypes.sizeof(buf)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
            info["commit_free_mb"] = buf[4] // 2**20
    return info


def pressure(cfg):
    sample = memory()
    record(**sample)
    return (
        sample["ram_free_mb"] < cfg.ram_reserve_mb
        or sample.get("commit_free_mb", float("inf")) < cfg.commit_reserve_mb
    )


@contextmanager
def lease(cfg):
    """FIFO within priority, non-preemptive. Processes sharing ROOT coordinate locally."""
    if not cfg.priority_queue or _held.get():
        yield
        return
    cfg.root.mkdir(parents=True, exist_ok=True)
    ident = uuid.uuid4().hex
    me = psutil.Process()
    priority = {"interactive": 0, "evaluation": 1, "index": 2}[cfg.workload]
    start = time.monotonic()
    with closing(sqlite3.connect(cfg.root / "workloads.sqlite", timeout=10)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS queue(id TEXT PRIMARY KEY,pid INTEGER,born REAL,priority INTEGER,busy INTEGER)"
        )
        with db:
            db.execute(
                "INSERT INTO queue VALUES(?,?,?,?,0)", (ident, me.pid, me.create_time(), priority)
            )
        try:
            while True:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    key, pid, born = db.execute(
                        "SELECT id,pid,born FROM queue ORDER BY busy DESC,priority,rowid LIMIT 1"
                    ).fetchone()
                    if key == ident:
                        db.execute("UPDATE queue SET busy=1 WHERE id=?", (ident,))
                        break
                    try:
                        stale = psutil.Process(pid).create_time() != born
                    except psutil.NoSuchProcess:
                        stale = True
                    except psutil.AccessDenied:
                        stale = False
                    if stale:
                        db.execute("DELETE FROM queue WHERE id=?", (key,))
                        continue
                if time.monotonic() - start > cfg.seconds:
                    raise TimeoutError("Local resource queue timed out")
                time.sleep(0.15)
            add("resource_wait_s", time.monotonic() - start)
            token = _held.set(True)
            try:
                yield
            finally:
                _held.reset(token)
        finally:
            with db:
                db.execute("DELETE FROM queue WHERE id=?", (ident,))


def placement(cfg, role):
    device = getattr(cfg, role + "_device", None) or cfg.device
    fp16 = getattr(cfg, role + "_fp16", False) and device.startswith("cuda")
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            if not cfg.allow_cpu_fallback:
                raise RuntimeError("CUDA is unavailable and CPU fallback is disabled")
            log.warning("CUDA unavailable. %s will use CPU FP32", role)
            return "cpu", False
        free, _ = torch.cuda.mem_get_info(None if device == "cuda" else device)
        record(**{role + "_free_vram_mb": free // 2**20})
        if free // 2**20 < (1100 if fp16 else 2200) + cfg.gpu_reserve_mb:
            if not cfg.allow_cpu_fallback:
                raise RuntimeError("Insufficient free VRAM for " + role)
            log.warning("Insufficient GPU headroom. %s will use CPU FP32", role)
            return "cpu", False
    return device, fp16


def run_batched(adapter, role, fn, batch):
    """Shrink failing CUDA batches before allowing a reported CPU fallback."""
    while True:
        device, fp16 = adapter.execution
        record(
            **{
                role + "_device": device,
                role + "_precision": "fp16" if fp16 else "fp32",
                role + "_batch": batch,
            }
        )
        try:
            with timed(role + "_compute_s"):
                return fn(batch)
        except RuntimeError as exc:
            if not device.startswith("cuda") or "out of memory" not in str(exc).lower():
                raise
            if batch == 1 and not adapter.cfg.allow_cpu_fallback:
                raise
        import torch

        if batch > 1:
            batch = max(1, batch // 2)
            log.warning("%s CUDA memory pressure. Retrying batch %d", role, batch)
        else:
            log.warning("%s CUDA out of memory at batch one. Falling back to CPU FP32", role)
            adapter.__dict__.pop("model", None)
            adapter.execution = ("cpu", False)
        torch.cuda.empty_cache()
        add("oom_retries")

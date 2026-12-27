"""Read-only live progress viewer for RAPTOR and GraphRAG indexing."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import urllib.request
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "data" / "runs"
AUX_DB = PROJECT_ROOT / "data" / "auxiliary.sqlite"

RE_BUILDING = re.compile(r"^Building (raptor|graph) for (\d+) original children from (\S+)")
RE_SAVED = re.compile(r"^Saved (\d+) new checkpoints, reused (\d+)")
RE_PUBLISHED = re.compile(r"^Published (raptor|graph) snapshot (\S+)")
RE_REJECTED = re.compile(r"^Graph rejected (\d+) unsupported or ambiguous records")
RE_EMBED_DONE = re.compile(
    r"Inference Embeddings:\s+100%\|.*?\|\s*\d+/\d+\s+\[[^,]+,\s*([\d.]+)(s/it|it/s)\]"
)


@dataclass
class IndexProgress:
    kind: str
    started: bool = False
    published: bool = False
    snapshot_id: str | None = None
    total_leaves: int = 7530
    build_name: str | None = None
    level: int = 0
    phase: str = "Pending"
    saved_new: int = 0
    reused: int = 0
    llm_calls: int = 0
    llm_retries_est: int = 0
    fallbacks: int = 0
    rejected_records: int | None = None
    # Per-level tracking for RAPTOR
    level_summaries_at_start: int = 0
    level_nodes_known: int | None = None
    level_embed_batches: int = 0
    level_embed_items_est: int = 0
    # Graph tracking
    graph_extractions_done: int = 0
    graph_comm_summaries: int = 0
    graph_embed_batches: int = 0
    # Recent timing samples
    llm_durations: list[float] = field(default_factory=list)
    llm_tps: list[float] = field(default_factory=list)
    embed_durations: list[float] = field(default_factory=list)
    total_llm_seconds: float = 0.0
    total_llm_calls: int = 0
    total_embed_seconds: float = 0.0
    total_embed_batches: int = 0
    last_llm_schema: str | None = None


@dataclass
class RunState:
    log_path: Path | None = None
    out_path: Path | None = None
    monitor_path: Path | None = None
    active_kind: str | None = None
    raptor: IndexProgress = field(default_factory=lambda: IndexProgress("raptor"))
    graph: IndexProgress = field(default_factory=lambda: IndexProgress("graph"))
    recent_events: list[str] = field(default_factory=list)
    batch_size: int = 4
    in_embed_batch: bool = False
    last_log_line_count: int = 0


def find_latest_log(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_file() else None
    if not RUNS_DIR.is_dir():
        return None
    logs = (p for pattern in ("index-*.log", "graph-resume-*.log") for p in RUNS_DIR.glob(pattern))
    return max(logs, key=lambda p: p.stat().st_mtime, default=None)


def detect_batch_size(log_path: Path | None) -> int:
    # scripts/index_local.py sets BATCH=4; fallback to 4 if log belongs to index-*.log
    if log_path and log_path.name.startswith(("index-", "graph-resume-")):
        return 4
    return 8


def parse_log(log_path: Path | None, out_path: Path | None) -> RunState:
    state = RunState(log_path=log_path, out_path=out_path, batch_size=detect_batch_size(log_path))
    if log_path is not None:
        mon = log_path.with_suffix(".monitor.jsonl")
        if mon.is_file():
            state.monitor_path = mon

    if log_path is None or not log_path.is_file():
        return state

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    state.last_log_line_count = len(lines)

    # Track whether we were previously in embedding for RAPTOR level transitions
    raptor_was_embedding = False
    # Track checkpoints before current level's embed started
    summaries_completed_before_embed = 0

    def push_event(msg: str) -> None:
        state.recent_events.append(msg)
        if len(state.recent_events) > 6:
            state.recent_events.pop(0)

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        m_build = RE_BUILDING.match(line)
        if m_build:
            kind, n_leaves, build_name = m_build.group(1), int(m_build.group(2)), m_build.group(3)
            state.active_kind = kind
            prog = state.raptor if kind == "raptor" else state.graph
            prog.started = True
            prog.total_leaves = n_leaves
            prog.build_name = build_name
            if kind == "raptor":
                prog.level = 1
                prog.phase = "Level 1: Clustering & LLM Summaries"
                raptor_was_embedding = False
                summaries_completed_before_embed = 0
            else:
                prog.phase = "Phase 1: Entity & Relation Extraction"
            push_event(line)
            continue

        m_pub = RE_PUBLISHED.match(line)
        if m_pub:
            kind, sid = m_pub.group(1), m_pub.group(2)
            prog = state.raptor if kind == "raptor" else state.graph
            prog.published = True
            prog.snapshot_id = sid
            prog.phase = "Published"
            push_event(line)
            continue

        m_saved = RE_SAVED.match(line)
        if m_saved and state.active_kind:
            saved_new, reused = int(m_saved.group(1)), int(m_saved.group(2))
            prog = state.raptor if state.active_kind == "raptor" else state.graph
            prog.saved_new = saved_new
            prog.reused = reused
            if state.active_kind == "raptor" and not raptor_was_embedding:
                summaries_completed_before_embed = saved_new + reused
            continue

        if "Using extractive fallback." in line and state.active_kind:
            prog = state.raptor if state.active_kind == "raptor" else state.graph
            prog.fallbacks += 1
            continue

        m_rej = RE_REJECTED.match(line)
        if m_rej:
            state.graph.rejected_records = int(m_rej.group(1))
            state.graph.phase = "Phase 2: Community Reports (LLM Summaries)"
            push_event(line)
            continue

        if line.startswith("{"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                rec = None
            if isinstance(rec, dict) and "schema" in rec and state.active_kind:
                prog = state.raptor if state.active_kind == "raptor" else state.graph
                schema = rec.get("schema")
                prog.last_llm_schema = schema
                if isinstance(rec.get("seconds"), (int, float)):
                    sec = float(rec["seconds"])
                    prog.total_llm_seconds += sec
                    prog.total_llm_calls += 1
                    prog.llm_durations.append(sec)
                    if len(prog.llm_durations) > 40:
                        prog.llm_durations.pop(0)
                if isinstance(rec.get("tokens_s"), (int, float)):
                    prog.llm_tps.append(float(rec["tokens_s"]))
                    if len(prog.llm_tps) > 40:
                        prog.llm_tps.pop(0)

                if state.active_kind == "raptor":
                    if raptor_was_embedding:
                        # Transitioned from embedding of level L to summarizing level L+1
                        prog.level += 1
                        raptor_was_embedding = False
                        prog.level_embed_batches = 0
                        prog.level_embed_items_est = 0
                        prog.level_nodes_known = None
                        prog.level_summaries_at_start = prog.saved_new + prog.reused
                    prog.phase = f"Level {prog.level}: Clustering & LLM Summaries"
                    prog.llm_calls += 1
                else:
                    prog.llm_calls += 1
                    if schema == "Extraction":
                        prog.phase = "Phase 1: Entity & Relation Extraction"
                        prog.graph_extractions_done += 1
                    elif schema == "Abstract":
                        prog.phase = "Phase 2: Community Reports (LLM Summaries)"
                        prog.graph_comm_summaries += 1
                continue

        if line.startswith("pre tokenize:") or line.startswith("Inference Embeddings:"):
            if line.startswith("Inference Embeddings:") and "  0%|" in line:
                state.in_embed_batch = True
                continue
            m_emb = RE_EMBED_DONE.search(line)
            if m_emb and state.in_embed_batch and state.active_kind:
                state.in_embed_batch = False
                val = float(m_emb.group(1))
                dur = val if m_emb.group(2) == "s/it" else (1.0 / val if val > 0 else 0.0)
                prog = state.raptor if state.active_kind == "raptor" else state.graph
                prog.total_embed_seconds += dur
                prog.total_embed_batches += 1
                prog.embed_durations.append(dur)
                if len(prog.embed_durations) > 40:
                    prog.embed_durations.pop(0)

                if state.active_kind == "raptor":
                    if not raptor_was_embedding:
                        raptor_was_embedding = True
                        # Exact count of summaries generated in this level before embedding began:
                        # saved_new + reused at end of summarization (plus up to 0..9 since last 'Saved')
                        approx_after_saved = max(
                            summaries_completed_before_embed,
                            prog.saved_new + prog.reused,
                        )
                        # In Level 1, check how many Abstract calls happened since last Saved line
                        if prog.level == 1:
                            prog.level_nodes_known = max(
                                approx_after_saved - prog.level_summaries_at_start,
                                1,
                            )
                        else:
                            prog.level_nodes_known = max(
                                approx_after_saved - prog.level_summaries_at_start,
                                1,
                            )
                    prog.level_embed_batches += 1
                    prog.level_embed_items_est = prog.level_embed_batches * state.batch_size
                    if prog.level_nodes_known:
                        prog.level_embed_items_est = min(
                            prog.level_embed_items_est, prog.level_nodes_known
                        )
                    prog.phase = f"Level {prog.level}: Embedding Summaries (BGE-M3 CPU)"
                else:
                    prog.graph_embed_batches += 1
                    prog.phase = "Phase 3: Embedding Community Reports (BGE-M3 CPU)"

    # Refine Level 1 exact node count if we saw non-retry LLM calls after the last 'Saved' before embeddings
    if state.raptor.started and raptor_was_embedding and state.raptor.level == 1:
        # Check lines right before first Inference Embeddings
        first_emb_idx = next(
            (i for i, line in enumerate(lines) if "Inference Embeddings:" in line),
            None,
        )
        if first_emb_idx is not None:
            last_saved_idx = -1
            last_saved_total = 0
            for i in range(first_emb_idx):
                m = RE_SAVED.match(lines[i].strip())
                if m:
                    last_saved_idx = i
                    last_saved_total = int(m.group(1)) + int(m.group(2))
            extra_abstracts = sum(
                1
                for line in lines[last_saved_idx + 1 : first_emb_idx]
                if line.strip().startswith('{"model":') and '"Abstract"' in line
            )
            if last_saved_total > 0:
                state.raptor.level_nodes_known = last_saved_total + min(extra_abstracts, 9)

    # Also check .out file for final published JSON records
    if out_path is not None and out_path.is_file():
        for raw in out_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if not s.startswith("{"):
                continue
            try:
                res = json.loads(s)
            except json.JSONDecodeError:
                continue
            if res.get("index") == "raptor":
                state.raptor.published = True
                state.raptor.snapshot_id = res.get("id")
                state.raptor.phase = "Published"
            elif res.get("index") == "graph":
                state.graph.published = True
                state.graph.snapshot_id = res.get("id")
                state.graph.phase = "Published"

    return state


def read_sqlite_stats() -> dict:
    if not AUX_DB.is_file():
        return {"exists": False}
    try:
        uri = AUX_DB.resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=2) as db:
            total = db.execute("SELECT COUNT(*) FROM work").fetchone()[0]
            counts=dict(db.execute("""SELECT CASE WHEN typeof(body)='blob' THEN CAST(substr(body,5,1) AS TEXT)
                ELSE substr(body,1,1) END AS prefix,count(*) FROM work GROUP BY prefix"""))
            strs,vecs,objs=(counts.get(key,0) for key in ('"','[','{'))
            snaps = []
            for sid, body, active in db.execute(
                "SELECT id, body, id IN (SELECT id FROM active) FROM snapshots"
            ):
                try:
                    meta = json.loads(zlib.decompress(body[5:]) if isinstance(body,bytes) else body)
                    snaps.append(
                        dict(
                            id=sid[:10],
                            active=bool(active),
                            build=meta.get("build"),
                            kind=meta.get("meta", {}).get("kind", "?"),
                            leaves=len(meta.get("leaves", {})),
                            nodes=len(meta.get("nodes", {})),
                            entities=len(meta.get("entities", {})),
                            edges=len(meta.get("edges", {})),
                        )
                    )
                except Exception:
                    pass
            active_count = db.execute("SELECT COUNT(*) FROM active").fetchone()[0]
        return {
            "exists": True,
            "total": total,
            "summaries": strs,
            "vectors": vecs,
            "extractions": objs,
            "snapshots": snaps,
            "active_count": active_count,
            "mtime": AUX_DB.stat().st_mtime,
        }
    except Exception as exc:
        return {"exists": True, "error": str(exc)}


def read_process_info() -> dict | None:
    if psutil is None:
        return None
    try:
        workers = []
        for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time", "memory_info"]):
            name = (proc.info.get("name") or "").lower()
            if "python" not in name:
                continue
            cmd = " ".join(proc.info.get("cmdline") or [])
            if "resume_graph.py" in cmd or "index_local.py" in cmd or ("hp-rag" in cmd and "index" in cmd):
                rss_mb = (proc.info["memory_info"].rss >> 20) if proc.info.get("memory_info") else 0
                uptime_s = max(0, int(time.time() - proc.info["create_time"]))
                workers.append({
                    "pid": proc.info["pid"],
                    "rss_mb": rss_mb,
                    "uptime": str(timedelta(seconds=uptime_s)),
                    "cmd": cmd,
                })
        # On Windows the venv launcher and worker share the script name.
        return max(workers, key=lambda item: item["rss_mb"], default=None)
    except Exception:
        return None
    return None


def read_services_and_gpu(monitor_path: Path | None) -> dict:
    info: dict = {}
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with client.open("http://127.0.0.1:11434/api/ps", timeout=1.5) as resp:
            data = json.load(resp)
        info["ollama"] = [m.get("name") for m in data.get("models", [])]
    except Exception:
        info["ollama"] = None

    try:
        with client.open("http://127.0.0.1:6333/aliases", timeout=1.5) as resp:
            data = json.load(resp)
        aliases = [a.get("alias_name") for a in data.get("result", {}).get("aliases", [])]
        info["qdrant"] = "hp_semantic" in aliases
    except Exception:
        info["qdrant"] = None

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        ).splitlines()[0]
        gpu, vram, temp = map(int, out.split(","))
        info["gpu"] = {"util": gpu, "vram_mb": vram, "temp_c": temp}
    except Exception:
        info["gpu"] = None

    if monitor_path is not None and monitor_path.is_file():
        try:
            last_line = monitor_path.read_text(encoding="utf-8", errors="replace").splitlines()[-1]
            info["monitor"] = json.loads(last_line)
        except Exception:
            pass
    return info


def progress_bar(done: int, total: int, width: int = 28) -> str:
    if total <= 0:
        return "[" + "?" * width + "]"
    ratio = max(0.0, min(1.0, done / total))
    filled = int(round(ratio * width))
    return "[" + "#" * filled + "." * (width - filled) + f"] {ratio * 100:5.1f}%"


def fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds > 7 * 86400:
        return "calculating..."
    return str(timedelta(seconds=int(seconds)))


def estimate_raptor_levels(level1_nodes: int) -> list[tuple[int, int]]:
    # Upper-bound tree geometry estimate with cluster_size=4
    levels = [(1, level1_nodes)]
    cur = level1_nodes
    for lvl in (2, 3, 4):
        if cur <= 1:
            break
        cur = max(1, (cur + 3) // 4)
        levels.append((lvl, cur))
    return levels


def fmt_clock(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds > 7 * 86400:
        return "?"
    target = datetime.now() + timedelta(seconds=int(seconds))
    if target.date() == datetime.now().date():
        return target.strftime("%H:%M")
    return target.strftime("%a %H:%M")


def compute_etas(state: RunState) -> dict:
    r = state.raptor
    g = state.graph

    # Observed embedding speed (sec per vector), preferring recent rolling window for consistency
    if r.embed_durations:
        embed_vec_s = (sum(r.embed_durations) / len(r.embed_durations)) / state.batch_size
    elif g.embed_durations:
        embed_vec_s = (sum(g.embed_durations) / len(g.embed_durations)) / state.batch_size
    elif r.total_embed_batches >= 1:
        embed_vec_s = (r.total_embed_seconds / r.total_embed_batches) / state.batch_size
    elif g.total_embed_batches >= 1:
        embed_vec_s = (g.total_embed_seconds / g.total_embed_batches) / state.batch_size
    else:
        embed_vec_s = 1.0

    # Observed RAPTOR LLM speed (sec per new summary, accounting for ~13% retry/reload overhead)
    if r.total_llm_calls >= 10:
        raptor_sum_s = (r.total_llm_seconds / r.total_llm_calls) * 1.15
    else:
        raptor_sum_s = 2.8

    # 1. RAPTOR remaining time
    raptor_cur_s = 0.0
    raptor_future_s = 0.0
    raptor_rem_s: float | None = None
    if r.published:
        raptor_rem_s = 0.0
    elif r.started:
        if "Embedding" in r.phase:
            target = r.level_nodes_known or 0
            rem_embed = max(0, target - r.level_embed_items_est)
            raptor_cur_s = rem_embed * embed_vec_s
            cur_nodes = target
        else:
            est_target = (
                max(1, (r.total_leaves + 3) // 4)
                if r.level == 1
                else max(1, (r.level_nodes_known or 470) // 4)
            )
            done_sum = max(0, (r.saved_new + r.reused) - r.level_summaries_at_start)
            rem_sum = max(0, est_target - done_sum)
            raptor_cur_s = rem_sum * raptor_sum_s + est_target * embed_vec_s
            cur_nodes = est_target

        future_nodes = 0
        lvl = r.level + 1
        while lvl <= 4 and cur_nodes > 1:
            cur_nodes = max(1, (cur_nodes + 3) // 4)
            future_nodes += cur_nodes
            lvl += 1
        raptor_future_s = future_nodes * (raptor_sum_s + embed_vec_s)
        raptor_rem_s = raptor_cur_s + raptor_future_s

    # 2. GraphRAG remaining time
    graph_rem_s: float | None = None
    graph_range_s: tuple[float, float] | None = None
    graph_note = ""
    est_comm_nodes = max(50, int(g.total_leaves * 0.04))  # ~300 community summaries rough est.
    est_comm_s = est_comm_nodes * (raptor_sum_s + embed_vec_s)

    if g.published:
        graph_rem_s = 0.0
    elif g.started:
        if "Phase 1" in g.phase:
            done = min(g.total_leaves, max(g.graph_extractions_done, g.saved_new + g.reused))
            rem_leaves = max(0, g.total_leaves - done)
            if g.total_llm_calls >= 5:
                avg_leaf_s = (g.total_llm_seconds / g.total_llm_calls) * 1.08
                graph_note = "live rate"
            else:
                avg_leaf_s = 4.2
                graph_note = "early est."
            graph_rem_s = rem_leaves * avg_leaf_s + est_comm_s
        elif "Phase 2" in g.phase:
            rem_comm = max(20, est_comm_nodes - g.graph_comm_summaries)
            avg_s = (
                (sum(g.llm_durations) / len(g.llm_durations)) * 1.15
                if g.llm_durations
                else raptor_sum_s
            )
            graph_rem_s = rem_comm * avg_s + max(g.graph_comm_summaries, est_comm_nodes) * embed_vec_s
            graph_note = "live community rate"
        else:
            done_vecs = g.graph_embed_batches * state.batch_size
            target_vecs = max(done_vecs + 20, g.graph_comm_summaries or est_comm_nodes)
            graph_rem_s = max(0, target_vecs - done_vecs) * embed_vec_s
            graph_note = "embedding phase"
    else:
        # Pre-start ballpark before GraphRAG begins: ~3.0s to 6.0s per leaf + community reports
        low_s = g.total_leaves * 3.0 + est_comm_s
        high_s = g.total_leaves * 6.0 + est_comm_s
        graph_range_s = (low_s, high_s)

    return dict(
        embed_vec_s=embed_vec_s,
        raptor_sum_s=raptor_sum_s,
        raptor_cur_s=raptor_cur_s,
        raptor_future_s=raptor_future_s,
        raptor_rem_s=raptor_rem_s,
        graph_rem_s=graph_rem_s,
        graph_range_s=graph_range_s,
        graph_note=graph_note,
    )


def render(
    state: RunState,
    db_stats: dict,
    prev_db: dict | None,
    proc: dict | None,
    svc: dict,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"  HP-RAG Live Indexing Monitor   |   {now}")
    lines.append("=" * 78)

    # Process & Services
    if proc:
        lines.append(
            f"Process   : PID {proc['pid']} (RUNNING) | Uptime {proc['uptime']} | RAM {proc['rss_mb']} MB"
        )
    elif svc.get("monitor", {}).get("running") is True:
        mon = svc["monitor"]
        lines.append(
            f"Process   : RUNNING (via monitor @ {mon.get('at', '?')}) | Free RAM {mon.get('free', '?')} MB"
        )
    else:
        lines.append("Process   : No local indexing Python PID visible (or finished / external)")

    if state.log_path:
        log_age = max(0, int(time.time() - state.log_path.stat().st_mtime))
        lines.append(
            f"Run Log   : {state.log_path.name} ({state.log_path.stat().st_size:,} B, updated {log_age}s ago)"
        )
    else:
        lines.append("Run Log   : None found in data/runs/index-*.log")

    svc_parts = []
    if svc.get("qdrant") is True:
        svc_parts.append("Qdrant: OK")
    elif svc.get("qdrant") is False:
        svc_parts.append("Qdrant: MISSING alias")
    else:
        svc_parts.append("Qdrant: unreachable")

    ollama_models = svc.get("ollama")
    if ollama_models is not None:
        svc_parts.append("Ollama: " + (", ".join(ollama_models) if ollama_models else "idle/unloaded"))
    else:
        svc_parts.append("Ollama: unreachable")

    gpu = svc.get("gpu") or (
        {
            "util": svc["monitor"].get("gpu"),
            "vram_mb": svc["monitor"].get("vram"),
            "temp_c": svc["monitor"].get("temp"),
        }
        if svc.get("monitor", {}).get("gpu") is not None
        else None
    )
    if gpu:
        svc_parts.append(f"GPU: {gpu['util']}% | VRAM: {gpu['vram_mb']} MB | {gpu['temp_c']}C")
    lines.append("Services  : " + " | ".join(svc_parts))

    lines.append("-" * 78)
    lines.append("PIPELINE STAGES & APPROX. REMAINING TIME")
    etas = compute_etas(state)

    # 1. RAPTOR summary + remaining time
    r = state.raptor
    if r.published:
        r_status = f"DONE (snapshot {str(r.snapshot_id)[:12]})"
        r_eta_line = "                 Remaining: 0:00:00 (published)"
    elif r.started:
        r_status = f"IN PROGRESS - {r.phase}"
        r_rem = etas["raptor_rem_s"]
        future_txt = (
            f" + L{r.level + 1}-L4 est.: ~{fmt_eta(etas['raptor_future_s'])}"
            if r.level < 4 and etas["raptor_future_s"] > 0
            else ""
        )
        r_eta_line = (
            f"                 Approx. remaining: ~{fmt_eta(r_rem)} "
            f"(L{r.level}: ~{fmt_eta(etas['raptor_cur_s'])}{future_txt}) -> ~{fmt_clock(r_rem)}"
        )
    else:
        r_status = "PENDING"
        r_eta_line = "                 Approx. remaining: waiting to start"
    lines.append(f"  [1] RAPTOR   : {r_status}")
    lines.append(r_eta_line)

    # 2. GraphRAG summary + remaining time
    g = state.graph
    if g.published:
        g_status = f"DONE (snapshot {str(g.snapshot_id)[:12]})"
        g_eta_line = "                 Remaining: 0:00:00 (published)"
    elif g.started:
        g_status = f"IN PROGRESS - {g.phase}"
        g_rem = etas["graph_rem_s"]
        g_eta_line = (
            f"                 Approx. remaining: ~{fmt_eta(g_rem)} "
            f"({etas['graph_note']}) -> ~{fmt_clock(g_rem)}"
        )
    else:
        g_status = f"PENDING (0 / {g.total_leaves:,} leaves extracted)"
        low_s, high_s = etas["graph_range_s"]
        g_eta_line = (
            f"                 Approx. remaining: ~{fmt_eta(low_s)} to ~{fmt_eta(high_s)} "
            f"(pre-start est. @ 3-6s/leaf; refines live)"
        )
    lines.append(f"  [2] GraphRAG : {g_status}")
    lines.append(g_eta_line)

    # Combined total remaining time
    if r.published and g.published:
        lines.append("  Total Est.   : 0:00:00 (both indexes published)")
    elif etas["graph_rem_s"] is not None:
        tot_s = (etas["raptor_rem_s"] or 0.0) + etas["graph_rem_s"]
        lines.append(f"  Total Est.   : ~{fmt_eta(tot_s)} remaining -> finishes ~{fmt_clock(tot_s)}")
    elif etas["raptor_rem_s"] is not None and etas["graph_range_s"] is not None:
        low_s, high_s = etas["graph_range_s"]
        tot_low = etas["raptor_rem_s"] + low_s
        tot_high = etas["raptor_rem_s"] + high_s
        lines.append(
            f"  Total Est.   : ~{fmt_eta(tot_low)} to ~{fmt_eta(tot_high)} remaining "
            f"(~{fmt_clock(tot_low)} to ~{fmt_clock(tot_high)})"
        )

    # Detailed active progress
    lines.append("-" * 78)
    if state.active_kind == "raptor" and not r.published:
        lines.append(f"CURRENT STAGE DETAIL: RAPTOR (Level {r.level} of up to 4)")
        if "Embedding" in r.phase:
            target = r.level_nodes_known or 0
            done = r.level_embed_items_est
            # Add live SQLite vector delta since log's last Saved line if applicable
            rem = max(0, target - done) if target else None
            avg_batch = (
                sum(r.embed_durations) / len(r.embed_durations) if r.embed_durations else None
            )
            vec_per_min = (state.batch_size * 60.0 / avg_batch) if avg_batch and avg_batch > 0 else None
            eta_s = (rem * avg_batch / state.batch_size) if (rem is not None and avg_batch) else None
            lines.append(f"  Reached   : {done:,} / {target:,} Level {r.level} node embeddings")
            lines.append(f"  Progress  : {progress_bar(done, target)}")
            lines.append(
                f"  Remaining : {rem:,} embeddings in Level {r.level}" if rem is not None else "  Remaining : unknown"
            )
            if avg_batch and vec_per_min:
                lines.append(
                    f"  Speed/ETA : {vec_per_min:.1f} vecs/min ({avg_batch:.2f}s / batch of {state.batch_size}) | Level {r.level} ETA: {fmt_eta(eta_s)}"
                )
            if r.level == 1 and target:
                est = estimate_raptor_levels(target)
                rem_levels = ", ".join(f"L{lvl} ~{cnt}" for lvl, cnt in est[1:])
                if rem_levels:
                    lines.append(f"  After L1  : Est. remaining RAPTOR tree levels ({rem_levels} nodes, <=4x reduction)")
        else:
            # Summarization phase
            est_target = (
                max(1, (r.total_leaves + 3) // 4)
                if r.level == 1
                else max(1, (r.level_nodes_known or 470) // 4)
            )
            done = max(0, (r.saved_new + r.reused) - r.level_summaries_at_start)
            avg_s = sum(r.llm_durations) / len(r.llm_durations) if r.llm_durations else None
            avg_tps = sum(r.llm_tps) / len(r.llm_tps) if r.llm_tps else None
            rem_est = max(0, est_target - done)
            eta_s = (rem_est * avg_s) if avg_s else None
            lines.append(
                f"  Reached   : {done:,} / ~{est_target:,} est. Level {r.level} summaries "
                f"(new={r.saved_new:,}, reused={r.reused:,}, fallbacks={r.fallbacks})"
            )
            lines.append(f"  Progress  : {progress_bar(min(done, est_target), est_target)}")
            lines.append(f"  Remaining : ~{rem_est:,} est. summaries, then Level {r.level} embeddings")
            if avg_s:
                tps_txt = f", {avg_tps:.1f} tok/s" if avg_tps else ""
                lines.append(
                    f"  Speed/ETA : {60.0 / avg_s:.1f} calls/min ({avg_s:.2f}s/call{tps_txt}) | Est. L{r.level} summary ETA: {fmt_eta(eta_s)}"
                )
        lines.append(
            f"  Next Index: GraphRAG ({g.total_leaves:,} leaf extractions + community reports + embeddings)"
        )

    elif state.active_kind == "graph" and not g.published:
        lines.append("CURRENT STAGE DETAIL: GraphRAG")
        if "Phase 1" in g.phase:
            # Note: each leaf extraction saves 1 checkpoint in auxiliary.sqlite
            done = max(g.graph_extractions_done, g.saved_new + g.reused)
            done = min(done, g.total_leaves)
            rem = max(0, g.total_leaves - done)
            avg_s = sum(g.llm_durations) / len(g.llm_durations) if g.llm_durations else None
            avg_tps = sum(g.llm_tps) / len(g.llm_tps) if g.llm_tps else None
            eta_s = (rem * avg_s) if avg_s else None
            lines.append(f"  Reached   : {done:,} / {g.total_leaves:,} leaf extractions (new={g.saved_new:,}, reused={g.reused:,})")
            lines.append(f"  Progress  : {progress_bar(done, g.total_leaves)}")
            lines.append(f"  Remaining : {rem:,} leaves, then community summaries & embeddings")
            if avg_s:
                tps_txt = f", {avg_tps:.1f} tok/s" if avg_tps else ""
                lines.append(
                    f"  Speed/ETA : {60.0 / avg_s:.1f} leaves/min ({avg_s:.2f}s/leaf{tps_txt}) | Phase 1 ETA: {fmt_eta(eta_s)}"
                )
        elif "Phase 2" in g.phase:
            avg_s = sum(g.llm_durations) / len(g.llm_durations) if g.llm_durations else None
            lines.append(f"  Reached   : {g.graph_comm_summaries:,} community summaries generated")
            if g.rejected_records is not None:
                lines.append(f"  Resolved  : Rejected {g.rejected_records:,} unsupported/ambiguous records")
            if avg_s:
                lines.append(f"  Speed     : {60.0 / avg_s:.1f} summaries/min ({avg_s:.2f}s/summary)")
            lines.append("  Remaining : Remaining community batches, then community embeddings")
        else:
            avg_batch = (
                sum(g.embed_durations) / len(g.embed_durations) if g.embed_durations else None
            )
            done_vecs = g.graph_embed_batches * state.batch_size
            lines.append(f"  Reached   : ~{done_vecs:,} community vectors embedded ({g.graph_embed_batches} batches)")
            if avg_batch:
                lines.append(f"  Speed     : {state.batch_size * 60.0 / avg_batch:.1f} vecs/min ({avg_batch:.2f}s/batch)")
            lines.append("  Remaining : Final validation & atomic snapshot publication")
    elif r.published and g.published:
        lines.append("ALL INDEXES PUBLISHED!")
    else:
        lines.append("Waiting for indexing activity...")

    # Live SQLite checkpoint stats
    lines.append("-" * 78)
    lines.append("AUXILIARY CHECKPOINT DB (data/auxiliary.sqlite - live read-only)")
    if not db_stats.get("exists"):
        lines.append("  Database does not exist yet.")
    elif "error" in db_stats:
        lines.append(f"  Read error: {db_stats['error']}")
    else:
        db_age = max(0, int(time.time() - db_stats["mtime"]))
        d_tot = f" (+{db_stats['total'] - prev_db['total']})" if prev_db and "total" in prev_db else ""
        d_sum = f" (+{db_stats['summaries'] - prev_db['summaries']})" if prev_db and "summaries" in prev_db else ""
        d_vec = f" (+{db_stats['vectors'] - prev_db['vectors']})" if prev_db and "vectors" in prev_db else ""
        d_ext = f" (+{db_stats['extractions'] - prev_db['extractions']})" if prev_db and "extractions" in prev_db else ""
        lines.append(
            f"  Work rows : {db_stats['total']:,}{d_tot}   (DB modified {db_age}s ago)"
        )
        lines.append(
            f"  Breakdown : summaries={db_stats['summaries']:,}{d_sum} | "
            f"vectors={db_stats['vectors']:,}{d_vec} | "
            f"extractions={db_stats['extractions']:,}{d_ext}"
        )
        full_snaps = [s for s in db_stats["snapshots"] if s["leaves"] >= 7000]
        sample_snaps = [s for s in db_stats["snapshots"] if s["leaves"] < 7000]
        lines.append(
            f"  Snapshots : {len(full_snaps)} full-corpus published, {len(sample_snaps)} sample/test snapshots"
        )

    if state.recent_events:
        lines.append("-" * 78)
        lines.append("RECENT MILESTONES")
        for ev in state.recent_events[-4:]:
            lines.append(f"  * {ev}")

    lines.append("=" * 78)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live read-only monitor for RAPTOR & GraphRAG indexing.")
    parser.add_argument("--log", type=Path, default=None, help="Explicit index or graph-resume log path")
    parser.add_argument("--interval", type=int, default=3, help="Refresh interval in seconds (default: 3)")
    parser.add_argument("--once", action="store_true", help="Print a single snapshot and exit")
    args = parser.parse_args()

    prev_db: dict | None = None
    try:
        while True:
            log_path = find_latest_log(args.log)
            out_path = log_path.with_suffix(".out") if log_path else None
            state = parse_log(log_path, out_path)
            db_stats = read_sqlite_stats()
            if state.graph.started and not state.raptor.started:
                for snap in db_stats.get("snapshots", []):
                    if (
                        snap["active"] and snap["kind"] == "raptor"
                        and snap["build"] == state.graph.build_name
                        and snap["leaves"] == state.graph.total_leaves
                    ):
                        state.raptor.published = True
                        state.raptor.snapshot_id = snap["id"]
                        break
            proc = read_process_info()
            svc = read_services_and_gpu(state.monitor_path)
            screen = render(state, db_stats, prev_db, proc, svc)

            if not args.once and sys.stdout.isatty():
                os.system("cls" if os.name == "nt" else "clear")
            print(screen, flush=True)

            if db_stats.get("exists") and "total" in db_stats:
                prev_db = db_stats
            if args.once or (state.raptor.published and state.graph.published):
                break
            time.sleep(max(1, args.interval))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

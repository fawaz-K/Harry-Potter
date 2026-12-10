"""Durable, versioned LangGraph session storage, independent of the corpus cache."""

import json
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from .knowledge import Summary

SCHEMA = 1


def saver(cfg):
    return SqliteSaver(sqlite3.connect(cfg.root / "threads.sqlite", check_same_thread=False))


def reset(cfg, thread):
    db = saver(cfg)
    try:
        db.delete_thread(thread)
    finally:
        db.conn.close()


def recent(llm, cfg, history):
    if len(history) <= cfg.recent_turns:
        return history
    older, latest = history[: -cfg.recent_turns], history[-cfg.recent_turns :]
    if llm.count(json.dumps(history, ensure_ascii=False)) <= cfg.history_limit:
        return history
    summary = llm.ask(
        "Condense old conversation for reference resolution. Preserve uncertainties. This is never evidence.",
        older,
        Summary,
    )
    return [dict(summary=summary.summary)] + latest

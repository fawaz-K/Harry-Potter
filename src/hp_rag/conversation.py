"""Durable, versioned LangGraph session storage, independent of the corpus cache."""

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

SCHEMA = 1


def saver(cfg):
    return SqliteSaver(sqlite3.connect(cfg.root / "threads.sqlite", check_same_thread=False))


def reset(cfg, thread):
    db = saver(cfg)
    try:
        db.delete_thread(thread)
    finally:
        db.conn.close()

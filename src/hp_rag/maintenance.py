"""Storage reporting and explicit, offline maintenance for private local data."""

import os
import re
import shutil
import sqlite3
import time
import uuid
import zlib
from contextlib import closing
from pathlib import Path

import psutil

from .config import digest


def pack(body):
    compressed = b"HPZ1" + body[0].encode() + zlib.compress(body.encode("utf-8"), 3)
    return compressed if len(compressed) < len(body.encode("utf-8")) else body


def unpack(body):
    if isinstance(body, str):
        return body
    if not body.startswith(b"HPZ1"):
        raise ValueError("Invalid auxiliary record")
    try:
        return zlib.decompress(body[5:]).decode("utf-8")
    except (UnicodeError, zlib.error) as exc:
        raise ValueError("Damaged compressed record") from exc


def size(path):
    try:
        if path.is_file():
            return path.stat().st_size
        return sum(
            (Path(folder) / file).stat().st_size
            for folder, _, files in os.walk(path)
            for file in files
        )
    except FileNotFoundError:
        return 0


def usage(cfg):
    root = cfg.root
    entries = {}
    for key in ("auxiliary", "interactive", "threads", "parents"):
        entries[key] = sum(
            size(root / (key + ".sqlite" + suffix)) for suffix in ("", "-wal", "-shm")
        )
    entries.update(
        vectors=size(root / "vectors"),
        backups=size(root / "backups"),
        corpus=size(root / "corpus"),
        models=size(Path(".runtime/models")),
        runs=size(root / "runs"),
    )
    if cfg.qdrant_storage.is_dir():
        for path in cfg.qdrant_storage.iterdir():
            if path.is_dir() and re.fullmatch(
                r"hp_semantic__[a-f0-9]{20}(__colbert16|__fp16)?", path.name
            ):
                entries[path.name] = size(path)
    return dict(
        bytes=entries,
        total=sum(entries.values()),
        free=shutil.disk_usage(root if root.exists() else ".").free,
        ram_available=psutil.virtual_memory().available,
        storage=cfg.vector_storage,
        colbert_pool=cfg.colbert_pool,
        limits_mb=dict(
            queries=cfg.query_cache_mb, scores=cfg.score_cache_mb, results=cfg.result_cache_mb
        ),
        timestamp=time.time(),
    )


def trim_vectors(folder, limit, *, apply):
    # Only disposable hash-named arrays directly inside the designated cache.
    files = []
    if folder.is_symlink() or folder.is_junction():
        raise ValueError("Refusing redirected cache")
    for file in folder.glob("*.npz"):
        if (
            not re.fullmatch(r"[a-f0-9]{64}\.npz", file.name)
            or file.is_symlink()
            or not file.is_file()
        ):
            continue
        try:
            stat = file.stat()
            files.append((stat.st_mtime_ns, file, stat.st_size))
        except FileNotFoundError:
            continue
    before = sum(n for _, _, n in files)
    left = before
    count = 0
    for _, path, n in sorted(files):
        if left <= limit:
            break
        if apply:
            path.unlink(missing_ok=True)
        left -= n
        count += 1
    return dict(dry_run=not apply, evictions=count, before=before, after=left)


def prune(db, keep):
    db.execute(
        """CREATE TEMP TABLE expired AS SELECT thread_id,checkpoint_ns,checkpoint_id FROM (
        SELECT thread_id,checkpoint_ns,checkpoint_id,row_number() OVER(
        PARTITION BY thread_id,checkpoint_ns ORDER BY checkpoint_id DESC) AS position FROM checkpoints)
        WHERE position>?""",
        (keep,),
    )
    count = db.execute("SELECT count(*) FROM expired").fetchone()[0]
    for table in ("writes", "checkpoints"):
        db.execute(
            f"DELETE FROM {table} WHERE (thread_id,checkpoint_ns,checkpoint_id) IN (SELECT * FROM expired)"
        )
    db.execute("""UPDATE checkpoints SET parent_checkpoint_id=NULL WHERE
        (thread_id,checkpoint_ns,parent_checkpoint_id) IN (SELECT * FROM expired)""")
    return count


def compress(db):
    changed = 0
    for table in ("work", "snapshots"):
        # Preserve all IDs and verify checksums against the uncompressed JSON.
        last = 0
        while row := db.execute(
            f"SELECT rowid,body,checksum FROM {table} WHERE rowid>? ORDER BY rowid LIMIT 1", (last,)
        ).fetchone():
            last, body, checksum = row
            original = unpack(body)
            if digest(original) != checksum:
                raise ValueError("Checksum failure, rolling back compaction")
            if isinstance(body, str):
                compact = pack(original)
                if isinstance(compact, bytes):
                    if unpack(compact) != original:
                        raise ValueError("Compression did not round trip")
                    db.execute(f"UPDATE {table} SET body=? WHERE rowid=?", (compact, last))
                    changed += 1
    return changed


def maintain(cfg, kind, apply=False):
    if kind == "vectors":
        return trim_vectors(cfg.root / "vectors", 0, apply=apply)
    if kind not in ("threads", "auxiliary"):
        raise ValueError("Unknown maintenance type")
    path = cfg.root / (kind + ".sqlite")
    if not path.is_file():
        raise FileNotFoundError(path)
    result = dict(dry_run=not apply, before=size(path))
    with closing(
        sqlite3.connect(
            path.resolve().as_uri() + ("?mode=rw" if apply else "?mode=ro"), uri=True, timeout=1
        )
    ) as db:
        if not apply:
            if kind == "threads":
                result["expired"] = db.execute(
                    """SELECT coalesce(sum(max(n-?,0)),0) FROM
                    (SELECT count(*) n FROM checkpoints GROUP BY thread_id,checkpoint_ns)""",
                    (cfg.retain_checkpoints,),
                ).fetchone()[0]
            else:
                result["uncompressed"] = sum(
                    db.execute(
                        f"SELECT count(*) FROM {table} WHERE typeof(body)='text'"
                    ).fetchone()[0]
                    for table in ("work", "snapshots")
                )
            return result
        with db:
            db.execute("BEGIN IMMEDIATE")
            backup = cfg.root / "backups" / f"{kind}-{uuid.uuid4().hex}.sqlite"
            backup.parent.mkdir(parents=True, exist_ok=True)
            with (
                closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as src,
                closing(sqlite3.connect(backup)) as out,
            ):
                src.backup(out)
                if out.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                    raise ValueError("Backup integrity check failed")
            result["backup"] = str(backup)
            result["changed"] = (
                prune(db, cfg.retain_checkpoints) if kind == "threads" else compress(db)
            )
        db.execute("VACUUM")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return dict(**result, after=size(path))

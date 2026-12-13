import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest
from dotenv import dotenv_values

from hp_rag.config import Settings
from hp_rag.gemini import Gemini, QuotaError


def test_example_has_no_key():
    template = Path(__file__).resolve().parents[1] / ".env.example"
    if dotenv_values(template).get("GEMINI_API_KEY"):
        pytest.fail("Keep GEMINI_API_KEY empty in the tracked example.")


def test_project_quota_migration_and_same_project_rotation(tmp_path):
    day = datetime.now(timezone.utc).date().isoformat()
    with sqlite3.connect(tmp_path / "gemini.sqlite") as db:
        db.execute("CREATE TABLE requests(t REAL, day TEXT)")
        db.execute("INSERT INTO requests VALUES(0,?)", (day,))
        db.execute("CREATE TABLE cache(k TEXT PRIMARY KEY,v TEXT)")
        db.execute("INSERT INTO cache VALUES('existing','1')")

    def adapter(project, key):
        return Gemini(
            Settings(
                _env_file=None,
                root=tmp_path,
                gemini_quota_project=project,
                gemini_api_key=key,
                gemini_enabled=False,
                daily_limit=1,
            )
        )

    old = adapter("default", "fixture-old")
    with pytest.raises(QuotaError):
        old.reserve()
    new = adapter("second", "fixture-new")
    new.reserve()
    with pytest.raises(QuotaError):
        adapter("second", "fixture-replacement").reserve()
    with pytest.raises(QuotaError):
        old.reserve()
    assert old.db.execute(
        "SELECT project,count(*) FROM requests GROUP BY project ORDER BY project"
    ).fetchall() == [("default", 1), ("second", 1)]
    assert new.db.execute("SELECT v FROM cache WHERE k='existing'").fetchone() == ("1",)
    assert new.db.execute("PRAGMA integrity_check").fetchone() == ("ok",)

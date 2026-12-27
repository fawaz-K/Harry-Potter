import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from snapshot_index import snapshot


def client(aliases, created):
    return SimpleNamespace(
        get_aliases=lambda: SimpleNamespace(aliases=aliases),
        list_snapshots=lambda name: [],
        create_snapshot=lambda name, wait: created.append(name) or SimpleNamespace(name="s1"),
    )


def test_snapshot_previews_by_default_and_follows_the_alias():
    created = []
    alias = SimpleNamespace(alias_name="hp_semantic", collection_name="build")
    assert "created" not in snapshot(client([alias], created)) and not created
    assert snapshot(client([alias], created), apply=True)["created"] == "s1"
    assert created == ["build"]
    with pytest.raises(RuntimeError):
        snapshot(client([], created), apply=True)

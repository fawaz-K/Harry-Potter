import re

import numpy as np
import pytest
from sample_books import fixture

from hp_rag.chunking import hierarchy
from hp_rag.config import Settings
from hp_rag.gemini import Gemini, QuotaError
from hp_rag.ingest import load


class Fake:
    def tokenizer(self, text, **kwargs):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}

    def sentence_vectors(self, units):
        return np.eye(len(units))


def test_semantic_coverage(tmp_path):
    version, chapters = load(fixture(tmp_path))
    c = chapters[0]
    c.text = ("One two three. Four five six!\n\nSeven eight nine? " * 20).strip()
    cfg = Settings(parent=30, child=10, parent_overlap=4, child_overlap=2)
    args = (c, version, Fake(), cfg)
    rows = list(hierarchy(*args))
    assert rows == list(hierarchy(*args))
    coverage = set()
    for p, children in rows:
        assert len(p["original_text"].split()) <= cfg.parent
        for ch in children:
            a, b = ch["start"], ch["end"]
            coverage.update(range(a, b))
            assert p["start"] <= a < b <= p["end"]
            assert ch["original_text"] == c.text[a:b]
            assert len(ch["original_text"].split()) <= cfg.child
    assert coverage == set(range(len(c.text)))


def test_offline_cache_and_limits(tmp_path):
    cfg = Settings(root=tmp_path, gemini_enabled=False, daily_limit=1)
    g = Gemini(cfg)
    with pytest.raises(RuntimeError, match="disabled"):
        g.count("test")
    g.client = object()
    assert g.cached(["key"], lambda: 3) == 3
    assert Gemini(cfg).cached(["key"], lambda: 0) == 3
    with pytest.raises(QuotaError):
        g.reserve()

import re

import numpy as np
import pytest

from hp_rag.chunking import hierarchy, passage
from hp_rag.config import Settings
from hp_rag.gemini import Gemini, QuotaError
from hp_rag.ingest import fixture, load


class Fake:
    def tokenizer(self, text, **kwargs):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}

    def sentence_vectors(self, units):
        return np.eye(len(units))

    def ask(self, prompt, data, schema):
        return schema(description="context")


def test_pairs(tmp_path):
    version, chapters = load(fixture(tmp_path))
    c = chapters[0]
    c.text = ("One two three. Four five six!\n\nSeven eight nine? " * 20).strip()
    cfg = Settings(parent=30, child=10, parent_overlap=4, child_overlap=2)
    spans = {}
    for exp in "ABCD":
        args = (c, version, exp, Fake(), cfg, Fake())
        rows = list(hierarchy(*args))
        assert rows == list(hierarchy(*args))
        spans[exp] = []
        coverage = set()
        for p, children in rows:
            for ch in children:
                a, b = ch["start"], ch["end"]
                coverage.update(range(a, b))
                assert p["start"] <= a < b <= p["end"]
                assert ch["original_text"] == c.text[a:b]
                assert len(c.text[a:b].split()) <= 10
                assert passage(ch).startswith("context") == (exp in "CD")
                spans[exp].append((a, b))
        assert coverage == set(range(len(c.text)))
    assert spans["A"] == spans["D"] and spans["B"] == spans["C"]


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

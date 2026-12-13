from sample_books import fixture
from test_chunks import Fake

from hp_rag.chunking import hierarchy
from hp_rag.config import Settings
from hp_rag.context import optimize
from hp_rag.generation import Answer, citations
from hp_rag.ingest import load


def test_context(tmp_path):
    v, chapters = load(fixture(tmp_path))
    ch = chapters[0]
    ch.text = ("Alpha. Beta. Gamma. " * 50).strip()
    cfg = Settings(parent=40, parent_overlap=10, child=10, child_overlap=2, output_tokens=10)
    rows = list(hierarchy(ch, v, Fake(), cfg))

    class Store:
        def parent(self, pid):
            return next(p for p, _ in rows if p["parent_id"] == pid)

    class LLM:
        def count(self, t):
            return len(t)

    sel = {
        c["child_id"]: dict(child=c, matches={"q": dict(rerank=i + 1)})
        for i, (_, cs) in enumerate(rows[:2])
        for c in cs[:1]
    }

    def run():
        return optimize(Store(), sel, "question", [], LLM(), cfg)

    e = run()
    assert len(e) == 1 and len(e[0]["anchors"]) == 2
    assert e[0]["text"] == ch.text[: e[0]["end"]]
    a = Answer(answer="fact", citations=["unknown"], insufficient_evidence=False)
    assert not citations(a, e)
    a.citations = [e[0]["id"]]
    assert citations(a, e)[0]["book_id"] == 1
    cfg.context_window = 50
    assert not run()

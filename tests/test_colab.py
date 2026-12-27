"""Exercise the notebook's CPU search on synthetic data without a Colab account."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def notebook():
    path = Path(__file__).resolve().parents[1] / "notebooks" / "qwen_colab.ipynb"
    namespace = {}
    for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(line for line in cell["source"] if not line.startswith("%pip"))
        code = compile(source, cell["id"], "exec")
        if cell["id"] == "search":
            exec(code, namespace)
        if cell["id"] == "paste":
            start = source.index("def paste_question")
            end = source.index("def generate_paste")
            exec("import json\n" + source[start:end], namespace)
    return namespace


def test_paste_rejects_unrelated_or_malformed_content(notebook):
    parse = notebook["paste_question"]
    row = dict(id="E1", source="b2:c3", start=2, end=6, text="Café")
    batch = dict(question="Where?", evidence=[row])
    assert parse("HP-RAG/1 " + json.dumps(batch)) == batch
    with pytest.raises(ValueError):
        parse(json.dumps(batch))
    for bad in (
        batch | {"history": []},
        batch | {"evidence": []},
        batch | {"evidence": [row | {"end": 9}]},
    ):
        with pytest.raises(ValueError):
            parse("HP-RAG/1 " + json.dumps(bad))


def test_notebook_search(notebook):
    books = {
        "book-1.txt": b"## First\r\n" + b"A " * 900 + b"bell.\r\n## Next\r\nSome clocks.",
        "book-5.txt": b"## Later\nThe harbor.",
    }
    rows = list(notebook["book_rows"](books))
    assert [r["start"] for r in rows] == [0, 1350, 0, 0]
    db = notebook["build_search"](rows)
    try:
        search = notebook["search_batch"]
        result = search(db, "Where?", openings=(1, 5))
        assert [r["source"] for r in result["evidence"]] == ["b1:c1", "b5:c1"]
        hit = search(db, "What rang?", keywords="bell")["evidence"][0]
        assert (hit["start"], hit["end"]) == (1350, 1805)
        with pytest.raises(ValueError, match="unavailable"):
            search(db, "Where?", openings=(1, 3))
        with pytest.raises(ValueError, match="No passages"):
            search(db, "Absent")
    finally:
        db.close()


def test_dashboard_export_selects_only_openings(notebook):
    rows = [
        dict(id="E1", source="b1:c1", start=0, text="One"),
        dict(id="E2", source="b5:c1", start=0, text="Five"),
        dict(id="E3", source="b1:c2", start=0, text="Later"),
    ]
    notebook["answer"] = lambda batch, settings=False: (batch["evidence"], settings)
    run = notebook["run_export"]
    evidence, settings = run(
        dict(question="Compare the opening settings of books 1 and 5.", evidence=rows)
    )
    assert settings
    assert [r["text"] for r in evidence] == ["One", "Five"]
    assert run(dict(question="What happens later?", evidence=rows)) == (rows, False)
    with pytest.raises(ValueError):
        run(dict(question="Where?", evidence=[]))

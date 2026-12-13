import pytest
from sample_books import fixture

from hp_rag.ingest import load


def test_corpus(tmp_path):
    path = fixture(tmp_path)
    version, chapters = load(path)
    assert len(set(c.source_id for c in chapters)) == 14
    assert (version, chapters) == load(path)
    assert "\n\n" in chapters[0].text
    (tmp_path / "book-1.txt").write_text("tamper")
    with pytest.raises(ValueError, match="checksum"):
        load(path)

from hp_rag.evaluation import aggregate, metrics


def test_metrics():
    gold = [dict(source_id="a", start=1, end=11), dict(source_id="b", start=0, end=4)]
    r = metrics([gold[0], gold[0], gold[1]], gold, 3)
    assert r["recall"] == r["mrr"] == 1 and r["precision"] == 2 / 3 and r["ndcg"] < 1
    assert aggregate([{"seconds": 1}, {"seconds": 3}])["seconds_p50"] == 2


def test_judge_setup():
    import os

    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    import pytest

    pytest.importorskip("ragas")
    from hp_rag.evaluation import judges

    assert len(judges(None, None)) == 3

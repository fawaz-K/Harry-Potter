from hp_rag.cli import build_parser
from hp_rag.config import COLLECTION


def test_single_pipeline_cli():
    parser = build_parser()
    assert COLLECTION == "hp_semantic"
    for cmd in ("status", "ingest", "inspect", "chat"):
        assert parser.parse_args([cmd]).command == cmd
    assert parser.parse_args(["query", "Who visited?"]).question == "Who visited?"
    assert parser.parse_args(["chat", "--thread", "research"]).thread == "research"

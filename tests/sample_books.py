"""Isolated miniature corpus for the semantic pipeline tests."""

import json

from hp_rag.ingest import write_book


def fixture(folder):
    books = [
        write_book(
            folder,
            i,
            f"Archive {i}",
            "synthetic",
            [
                ("The Gate", f"Mira carried key {i} to the blue gate.\n\nThe keeper waited."),
                ("The Observatory", f"At dusk, Nova mapped island {i}."),
            ],
        )
        for i in range(1, 8)
    ]
    path = folder / "manifest.json"
    path.write_text(json.dumps({"books": books}), encoding="utf-8")
    return path

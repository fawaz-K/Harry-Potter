"""Private preparation adapter for the fingerprinted, bookmarked PDF edition."""

import hashlib
import json
import re

import pymupdf

from .ingest import load, write_book

SHA = "29a4779794a47c5eeef4df7ccd8bfdbc32978e7dce89764777c547b0b602a694"
COUNTS = [17, 18, 22, 37, 38, 30, 37]


def extract(doc, first, stop):
    paragraphs = []
    for page in range(first, stop):
        blocks = doc[page - 1].get_text("dict", flags=0)["blocks"]

        def size(b):
            return round(b["lines"][0]["spans"][0]["size"])

        initial = ""
        if page == first:
            if size(blocks[0]) == 49:
                initial = blocks.pop(0)["lines"][0]["spans"][0]["text"]
            # Blank, chapter number, then one or two title lines.
            if [size(b) for b in blocks[:3]] != [14, 11, 20]:
                raise ValueError(f"Unexpected heading at page {page}")
            blocks = blocks[3:]
            if blocks and size(blocks[0]) == 20:
                blocks.pop(0)
        for i, b in enumerate(blocks):
            lines = ["".join(s["text"] for s in line["spans"]).strip() for line in b["lines"]]
            para = re.sub(r"(?<=-)\n", "", "\n".join(lines)).replace("\n", " ").strip()
            if not para:
                continue
            if paragraphs and not i and b["bbox"][0] < 75:
                paragraphs[-1] += ("" if paragraphs[-1].endswith("-") else " ") + para
            else:
                paragraphs.append(initial + para)
            initial = ""
    return "\n\n".join(paragraphs)


def split(pdf, folder):
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if sha != SHA:
        raise ValueError("Different PDF edition: verify bookmark and layout rules first")
    books = []
    with pymupdf.open(pdf) as doc:
        toc = doc.get_toc()
        for i, (level, name, page) in enumerate(toc):
            if level == 1 and name.startswith("Harry Potter and "):
                title = name
                sections = []
            elif name.startswith("Chapter ") or name == "Epilogue":
                if name == "Epilogue":
                    page += 1  # title-only leaf
                elif not name.startswith(f"Chapter {len(sections) + 1} - "):
                    raise ValueError(f"Unexpected numbering at {page}")
                sections.append((name.split(" - ", 1)[-1], extract(doc, page, toc[i + 1][2])))
            elif name == "Copyright page":
                if len(sections) != COUNTS[len(books)]:
                    raise ValueError("Incomplete book")
                books.append(
                    write_book(folder, len(books) + 1, title, doc.metadata["title"], sections)
                )
    path = folder / "manifest.json"
    path.write_text(
        json.dumps(dict(pdf_sha256=sha, books=books), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return load(path)

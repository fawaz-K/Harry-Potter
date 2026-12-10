"""Parse only edition-verified heading sequences. Offsets refer to cleaned chapters."""

import hashlib
import json
import posixpath
import re
import unicodedata
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile

from bs4 import BeautifulSoup
from defusedxml import ElementTree
from pydantic import BaseModel, Field

from .config import digest


class Book(BaseModel):
    book_id: int = Field(ge=1, le=7)
    title: str
    edition: str
    path: str
    sha256: str
    chapters: list[str] = Field(min_length=1)
    heading: str = r"^## (.+)$"
    remove_lines: list[str] = []


class Chapter(BaseModel):
    book_id: int
    book_title: str
    chapter_number: int
    chapter_title: str
    source_id: str
    source_hash: str
    text: str = Field(min_length=1)
    offsets: str = "Unicode code points [start,end)"


def read_epub(path):
    with ZipFile(path) as archive:

        def xml(name):
            return ElementTree.fromstring(archive.read(name))

        opf = xml("META-INF/container.xml").find(".//{*}rootfile").attrib["full-path"]
        root = xml(opf)
        files = {i.get("id"): i.get("href") for i in root.findall(".//{*}item")}
        parts = []
        for item in root.findall(".//{*}itemref"):
            name = posixpath.normpath(
                posixpath.join(posixpath.dirname(opf), unquote(files[item.get("idref")]))
            )
            soup = BeautifulSoup(archive.read(name), "html.parser", from_encoding="utf-8")
            for node in soup.select("nav,script,style"):
                node.decompose()
            for node in soup.select("h1,h2,h3,h4,p,li,pre,blockquote,div"):
                if not node.find(["p", "div", "li", "h1", "h2", "h3", "h4"]):
                    parts.append(node.get_text().strip())
        return "\n\n".join(parts)


def load(path: Path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    books = [Book.model_validate(b) for b in manifest["books"]]
    if [b.book_id for b in books] != list(range(1, 8)):
        raise ValueError("Expected seven ordered, unique book IDs")
    chapters = []
    for b in books:
        file = path.parent / b.path
        if hashlib.sha256(file.read_bytes()).hexdigest() != b.sha256:
            raise ValueError(f"Book {b.book_id} checksum mismatch")
        match file.suffix.lower():
            case ".epub":
                text = read_epub(file)
            case ".txt":
                text = file.read_text(encoding="utf-8-sig")
            case _:
                raise ValueError("Expected EPUB or UTF-8 TXT")
        text = unicodedata.normalize(
            "NFC", "\n".join(x for x in text.splitlines() if x not in b.remove_lines)
        )
        matches = list(re.finditer(b.heading, text, re.M))
        if [m[1].strip() for m in matches] != b.chapters:
            raise ValueError(
                f"Book {b.book_id}: chapter headings/count differ from edition manifest"
            )
        for i, m in enumerate(matches, 1):
            end = matches[i].start() if i < len(matches) else len(text)
            chapters.append(
                Chapter(
                    book_id=b.book_id,
                    book_title=b.title,
                    chapter_number=i,
                    chapter_title=b.chapters[i - 1],
                    source_id=f"b{b.book_id}:c{i}",
                    source_hash=b.sha256,
                    text=text[m.end() : end].strip(),
                )
            )
    return digest([manifest, [digest(c.text) for c in chapters]]), chapters


def write_book(folder, number, title, edition, sections):
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"book-{number}.txt"
    file.write_bytes("\n\n".join(f"## {name}\n{text}" for name, text in sections).encode())
    return Book(
        book_id=number,
        title=title,
        edition=edition,
        path=file.name,
        chapters=[name for name, _ in sections],
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
    ).model_dump()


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

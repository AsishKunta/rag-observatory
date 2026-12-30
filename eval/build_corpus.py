"""Rebuild eval/corpus from the original public-domain sources.

The extracted text is committed, so this is only needed to audit or refresh
it. Each download is checked against a pinned SHA-256: if a publisher changes
a page, the script stops, because new text may invalidate the questions.

    python eval/build_corpus.py [--from-dir DIR_WITH_DOWNLOADS]
"""

import argparse
import hashlib
import io
import re
from html.parser import HTMLParser
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
PEPS = "https://raw.githubusercontent.com/python/peps/e003f7d714e00bf9432f4caffe9b7f8e3a69282d/peps/"
SOURCES = {
    "pep-0684.rst": (PEPS + "pep-0684.rst", "f898eb4ef1d02e50a8d7fa1e3ce49d44dbbc779fb6c0a77525ae9d2ac15fc36b"),
    "pep-0703.rst": (PEPS + "pep-0703.rst", "8dfe19b2ab3b0ee783f922b533fed7b8018d6d90f3cec5534fd7baaa283a3470"),
    "sqlite-wal.html": (
        "https://www.sqlite.org/wal.html",
        "b413239fcbc674c5738d53e9c81da7777e15a55720e2a8aeee68e92f57a09ba7",
    ),
    "sqlite-locking.html": (
        "https://www.sqlite.org/lockingv3.html",
        "fa67031159fc0658b6e3fcfa4e446c140838c75cb813ff9fafd47fdae927936f",
    ),
    "nist-sp800-145.pdf": (
        "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-145.pdf",
        "7b0c1a9fdfc67218b8ba2098f448c100c27070db91736b3c87fed63bfa21d418",
    ),
    "nist-sp800-207.pdf": (
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf",
        "0290d6ece24874287316f4bf430fef770aa4ec08a2227c8f2c1e5b2ff975e03d",
    ),
}


class _TextExtractor(HTMLParser):
    BLOCKS = {"p", "div", "li", "ul", "ol", "dl", "dt", "dd", "h1", "h2", "h3", "h4", "table", "tr", "pre", "blockquote", "br"}
    SKIP = {"script", "style", "head"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag, attrs):
        self.skipping += tag in self.SKIP
        if tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        self.skipping -= tag in self.SKIP
        if tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(re.sub(r"\s+", " ", data))


# First words of each article, used to drop the site navigation above it.
HTML_STARTS = ("1. Overview", "This document was originally created")


def html_to_text(raw: bytes) -> str:
    parser = _TextExtractor()
    parser.feed(raw.decode("utf-8"))
    text = re.sub(r" *\n\s*", "\n\n", "".join(parser.parts))
    starts = [text.find(marker) for marker in HTML_STARTS if marker in text]
    return text[min(starts):].strip()


def pdf_to_text(raw: bytes) -> str:
    """Match DocumentService.extract_text_from_pdf, so chunks look like real uploads."""
    from pypdf import PdfReader

    return "\n\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages).strip()


def convert(name: str, raw: bytes) -> str:
    if name.endswith(".html"):
        return html_to_text(raw)
    if name.endswith(".pdf"):
        return pdf_to_text(raw)
    return raw.decode("utf-8").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, help="use already downloaded files instead of the network")
    args = parser.parse_args()

    CORPUS_DIR.mkdir(exist_ok=True)
    for name, (url, expected) in SOURCES.items():
        if args.from_dir:
            raw = (args.from_dir / name).read_bytes()
        else:
            import requests

            response = requests.get(url, timeout=60)
            response.raise_for_status()
            raw = response.content
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise SystemExit(f"{name}: source changed (sha256 {actual}); review the questions before updating.")
        target = CORPUS_DIR / f"{Path(name).stem}.txt"
        target.write_text(convert(name, raw) + "\n", encoding="utf-8")
        print(f"{target.name}: {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()

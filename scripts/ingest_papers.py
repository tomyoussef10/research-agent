"""Download the papers in scripts/papers.txt from arXiv and build the full-text index.

    python scripts/ingest_papers.py

Each run rebuilds data/papers.sqlite from the PDFs in data/papers/.
To add your own PDF, drop it in data/papers/ and add "<file stem> | <title>" to papers.txt.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402
import requests  # noqa: E402

from agent.core import Config  # noqa: E402
from agent.tools import PaperIndex  # noqa: E402

CHUNK_CHARS = 1000
OVERLAP = 200


def read_list(path: Path) -> list[tuple[str, str]]:
    lines = [line for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    return [tuple(part.strip() for part in line.split("|", 1)) for line in lines]


def download(pid: str, pdf_dir: Path) -> Path:
    path = pdf_dir / f"{pid}.pdf"
    if not path.exists():
        print(f"  downloading https://arxiv.org/pdf/{pid}")
        resp = requests.get(f"https://arxiv.org/pdf/{pid}", timeout=60)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        time.sleep(3)  # be polite to arXiv
    return path


def chunks(text: str) -> list[str]:
    text = " ".join(text.split())
    pieces = [text[i:i + CHUNK_CHARS] for i in range(0, len(text), CHUNK_CHARS - OVERLAP)]
    return [p for p in pieces if len(p) > 100]


def main() -> None:
    cfg = Config()
    cfg.pdf_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = []
    for pid, title in read_list(ROOT / "scripts" / "papers.txt"):
        try:
            pdf = download(pid, cfg.pdf_dir)
        except requests.RequestException as e:
            print(f"{title}: skipped ({e})")
            continue
        with pymupdf.open(pdf) as doc:
            paper = [(title, page_no, c) for page_no, page in enumerate(doc, 1) for c in chunks(page.get_text())]
        print(f"{title}: {len(paper)} chunks")
        rows += paper
    count = PaperIndex.build(cfg.paper_db, rows)
    print(f"\nIndexed {count} chunks into {cfg.paper_db} in {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()

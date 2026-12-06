"""Download arXiv PDFs from scripts/papers.txt into data/papers/ and rebuild data/papers.sqlite."""
import sys
import time
from pathlib import Path

import pymupdf
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import DEFAULT_DB, ROOT, build_index  # noqa: E402


def main() -> None:
    start, rows, pdf_dir = time.perf_counter(), [], ROOT / "data" / "papers"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    for line in (ROOT / "scripts" / "papers.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        pid, title = (p.strip() for p in line.split("|", 1))
        pdf = pdf_dir / f"{pid}.pdf"
        if not pdf.exists():
            print(f"  downloading https://arxiv.org/pdf/{pid}")
            try:
                resp = requests.get(f"https://arxiv.org/pdf/{pid}", timeout=60)
                resp.raise_for_status()
            except requests.RequestException as e:
                print(f"{title}: skipped ({e})")
                continue
            pdf.write_bytes(resp.content)
            time.sleep(3)
        with pymupdf.open(pdf) as doc:
            paper = [(title, pno, c) for pno, page in enumerate(doc, 1)
                     for txt in [" ".join(page.get_text().split())]
                     for i in range(0, len(txt), 800) if len(c := txt[i:i + 1000]) > 100]
        print(f"{title}: {len(paper)} chunks")
        rows += paper
    print(f"\nIndexed {build_index(DEFAULT_DB, rows)} chunks into {DEFAULT_DB} in {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()

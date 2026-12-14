import sys
import time
from pathlib import Path

import pymupdf
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import DEFAULT_DB, ROOT, build_index

ARXIV_DELAY_SECONDS = 3


def main() -> None:
    start = time.perf_counter()
    rows = []
    pdf_dir = ROOT / "data" / "papers"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    for line in (ROOT / "scripts" / "papers.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        arxiv_id, title = (part.strip() for part in line.split("|", 1))
        pdf = pdf_dir / f"{arxiv_id}.pdf"
        if not pdf.exists():
            print(f"  downloading https://arxiv.org/pdf/{arxiv_id}")
            try:
                response = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", timeout=60)
                response.raise_for_status()
            except requests.RequestException as e:
                print(f"{title}: skipped ({e})")
                continue
            pdf.write_bytes(response.content)
            time.sleep(ARXIV_DELAY_SECONDS)
        chunks = []
        with pymupdf.open(pdf) as doc:
            for page_number, page in enumerate(doc, 1):
                text = " ".join(page.get_text().split())
                for offset in range(0, len(text), 800):
                    chunk = text[offset:offset + 1000]
                    if len(chunk) > 100:
                        chunks.append((title, page_number, chunk))
        print(f"{title}: {len(chunks)} chunks")
        rows += chunks
    count = build_index(DEFAULT_DB, rows)
    print(f"\nIndexed {count} chunks into {DEFAULT_DB} in {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()

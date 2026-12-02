#!/usr/bin/env python3
"""Helper script to download open-access PDFs listed in literature/download_list.csv.

Uses legal open-access URLs only (publisher OA, arXiv, PMC, Unpaywall).
Does not bypass paywalls or use shadow libraries.
"""

import csv
import hashlib
from pathlib import Path
import re
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
DL_LIST = ROOT / "download_list.csv"
PDF_DIR = ROOT / "pdfs"
PDF_DIR.mkdir(parents=True, exist_ok=True)


def safe_filename(title: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:60]
    return f"{slug}.pdf"


def main() -> None:
    if not DL_LIST.exists():
        print(f"Missing {DL_LIST}")
        return

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; AcademicLitSurvey/1.0)",
        "Accept": "application/pdf,*/*",
    }

    with open(DL_LIST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Found {len(rows)} entries in {DL_LIST.name}")
    for row in rows:
        title = row.get("title", "").strip()
        url = row.get("best_oa_url", "").strip()
        if not url:
            print(f"[SKIP] No URL for: {title[:60]}")
            continue

        out_path = PDF_DIR / safe_filename(title)
        if out_path.exists():
            print(f"[EXISTS] {out_path.name}")
            continue

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if data[:4] == b"%PDF":
                out_path.write_bytes(data)
                sha = hashlib.sha256(data).hexdigest()[:12]
                print(f"[OK] {out_path.name} ({len(data)//1024} KB, sha256={sha})")
            else:
                print(f"[NOT_PDF] {title[:50]} -> {url} (open manually in browser)")
        except Exception as exc:
            print(f"[FAIL] {title[:50]} -> {exc} (open manually: {url})")
        time.sleep(0.5)


if __name__ == "__main__":
    main()

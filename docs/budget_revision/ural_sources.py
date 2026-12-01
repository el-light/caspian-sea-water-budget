"""Retrieve and inventory immutable public Kazhydromet Ural source files.

The archive HTML is saved before this command. Downloads are restricted to
explicit PDF links in that archive. Existing PDFs are never overwritten.
Run with --download for network retrieval; otherwise only inspect local files.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/validation/ural_kazhydromet_20261104"
SOURCE = DATA / "sources"
ARCHIVE = "https://www.kazhydromet.kz/ru/gidrologiya/basseyny-rek-ural-srednee-i-nizhnee-techenie-i-emba-1936-2024"
MULTIYEAR = "https://www.kazhydromet.kz/uploads/files/972/file/65b8c5054996amds-ural-1991-2000-gg.pdf"


def archive_links():
    html = (SOURCE / "ural_archive_index.html").read_text()
    links = re.findall(r'<a class="forecast-item" download href="([^"]+)">\s*<img[^>]+>\s*<span>(\d{4})</span>', html)
    return {int(year): "https://www.kazhydromet.kz" + url for url, year in links}


def fetch(item):
    name, url = item
    path = SOURCE / name
    if path.exists():
        if not path.read_bytes().startswith(b"%PDF-"):
            raise ValueError(f"Existing file is not a PDF: {path}")
        return name, "existing"
    request = urllib.request.Request(url, headers={"User-Agent": "CaspianResearch/1.0 (public hydrology source audit)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    if not payload.startswith(b"%PDF-"):
        raise ValueError(f"Response is not PDF: {url}")
    with path.open("xb") as handle:
        handle.write(payload)
    return name, f"downloaded {len(payload)} bytes"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--years", nargs="+", type=int, default=[1999, *range(2001, 2025)])
    args = parser.parse_args()
    links = archive_links()
    sources = {"ural_1991_2000.pdf": MULTIYEAR}
    sources.update({f"ural_{year}.pdf": links[year] for year in args.years})
    if args.download:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for name, status in pool.map(fetch, sources.items()):
                print(name, status, flush=True)
    records = []
    for name, url in sources.items():
        path = SOURCE / name
        if path.exists():
            payload = path.read_bytes()
            if not payload.startswith(b"%PDF-"):
                raise ValueError(f"Not a PDF: {path}")
            records.append({"filename": name, "url": url,
                            "retrieval_date_utc": "2026-11-04",
                            "size_bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest()})
    (DATA / "source_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    (DATA / "SHA256SUMS").write_text("".join(f"{r['sha256']}  sources/{r['filename']}\n" for r in records))
    print(f"Inventoried {len(records)} PDFs", flush=True)


if __name__ == "__main__":
    main()

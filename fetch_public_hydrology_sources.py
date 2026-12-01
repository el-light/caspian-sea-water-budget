"""Download discovered public hydrological sources, retaining originals and logs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/validation/public_hydrology_search_20261020"
SOURCES = {
    "jica_sefidrud_hydrology_2010.pdf": "https://openjicareport.jica.go.jp/pdf/12031381_01.pdf",
    "kazhydromet_hydrological_bulletin_2023.pdf": "https://www.kazhydromet.kz/uploads/files/2044/file/6938098a14d77egb_ru-09-12-2025.pdf",
    "volga_operator_republication_2022.html": "https://www.eprussia.ru/news/base/2023/5406990.htm",
    "volga_operator_republication_2024.html": "https://www.in-power.ru/news/ges/57330-volzhskaja-ges-uvelichila-vyrabotku-elektroenergii-v-2024-godu.html",
}


def fetch(item):
    name, url = item
    path = OUT / name
    row = {"file": name, "url": url, "accessed_utc": datetime.now(timezone.utc).isoformat()}
    try:
        if path.exists():
            body = path.read_bytes()
            row["status"] = "retained_existing"
        else:
            response = requests.get(url, timeout=(15, 45))
            response.raise_for_status()
            body = response.content
            if name.endswith(".pdf") and not body.startswith(b"%PDF"):
                raise ValueError("Expected PDF, received other content")
            with path.open("xb") as stream:
                stream.write(body)
            row["status"] = "downloaded"
            row["resolved_url"] = response.url
        row.update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    except (requests.RequestException, ValueError) as exc:
        row.update(status="unavailable", reason=str(exc))
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", choices=tuple(SOURCES))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items = [(name, url) for name, url in SOURCES.items() if not args.only or name in args.only]
    with ThreadPoolExecutor(max_workers=3) as executor:
        rows = list(executor.map(fetch, items))
    attempt = 1
    while (OUT / f"acquisition_{attempt:02d}.json").exists():
        attempt += 1
    with (OUT / f"acquisition_{attempt:02d}.json").open("x") as stream:
        json.dump(rows, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

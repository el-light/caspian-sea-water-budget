#!/usr/bin/env python3
"""Retrieve public primary-source evidence without replacing existing files."""
import argparse
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/validation/methodology_completion_20261020"
SOURCES = {
    "gchi_2023_revised.pdf": "https://www.gidrohim.com/sites/default/files/Ежегодник%202023_30.09.2024.pdf",
    "roshydromet_review_2024.pdf": "https://www.meteorf.gov.ru/upload/iblock/88f/Обзор%20за%202024%20год_300625.pdf",
    "sefidrud_astaneh_2025.pdf": "https://www.scirp.org/pdf/gep2025133_12173265.pdf",
    "sharifi_2024_southern_caspian.pdf": "https://oulurepo.oulu.fi/bitstream/handle/10024/50236/nbnfioulu-202406044200.pdf?isAllowed=y&sequence=1",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=tuple(SOURCES))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, url in SOURCES.items():
        if args.only and name != args.only:
            continue
        path = OUT / name
        if path.exists():
            content = path.read_bytes()
            status = "retained_existing"
        else:
            try:
                response = requests.get(url, timeout=45)
                response.raise_for_status()
                content = response.content
                if not content.startswith(b"%PDF"):
                    raise ValueError("Not a PDF response; no file written")
                with path.open("xb") as stream:
                    stream.write(content)
                status = "downloaded"
            except (requests.RequestException, ValueError) as exc:
                rows.append({"file": name, "url": url, "status": "unavailable", "reason": str(exc)})
                print(name, "unavailable:", exc, flush=True)
                continue
        rows.append({"file": name, "url": url, "status": status, "bytes": len(content),
                     "sha256": hashlib.sha256(content).hexdigest()})
        print(name, status, len(content), flush=True)
    # One attempt per invocation, with an immutable, numbered acquisition record.
    attempt = 1
    while (OUT / f"acquisition_{attempt:02d}.json").exists():
        attempt += 1
    (OUT / f"acquisition_{attempt:02d}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

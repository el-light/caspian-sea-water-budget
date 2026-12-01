"""Independent PDF-engine checks and visual QA for Ural monthly extraction."""
from __future__ import annotations

import calendar
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/validation/ural_kazhydromet_20261104"
QA = ROOT / "tmp/ural_v5_source_qa"


def main():
    QA.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA / "monthly_observations.csv")
    cards, checks = [], []
    for filename, source in frame.groupby("source_file", sort=True):
        path = DATA / "sources" / filename
        document = pdfium.PdfDocument(path)
        with pdfplumber.open(path) as pdf:
            for pno, page_rows in source.groupby("pdf_page"):
                page = pdf.pages[int(pno)-1]
                text = page.extract_text(x_tolerance=2, y_tolerance=3)
                lines = text.splitlines()
                if filename == "ural_1991_2000.pdf":
                    # The source page contains several station blocks; only
                    # compare the exact station's block and complete row keys.
                    for station, rows in page_rows.groupby("station"):
                        label = "Кушум" if station == "kushum" else "Махамбет"
                        block = text.split(label + "*")[-1] if label + "*" in text else text
                        block = re.split(r"\n\d+\. р\.", block)[0]
                        for year, values in rows.groupby("year"):
                            line = next(l for l in block.splitlines() if re.match(fr"^{year}\s", l))
                            raw = line.split()[1:]
                            expected = values.sort_values("month").source_token.tolist()
                            if raw != expected:
                                raise AssertionError((filename, pno, station, year, raw, expected))
                else:
                    line = next(l for l in lines if re.match(r"^Средн\.?\s", l) and len(l.split()) == 13)
                    raw = line.split()[1:]
                    expected = page_rows.sort_values("month").source_token.tolist()
                    if raw != expected:
                        raise AssertionError((filename, pno, raw, expected))
                image = document[int(pno)-1].render(scale=1.8).to_pil().convert("RGB")
                image.save(QA / f"{Path(filename).stem}_p{int(pno)}.png")
                # Contact sheets retain actual source heading/units and all 12
                # monthly means. Full-page images remain available for inspection.
                words = page.extract_words()
                summaries = [w for w in words if w["text"].strip() in ("Средн.", "Средн")]
                if filename != "ural_1991_2000.pdf" and summaries:
                    y = max(w["top"] for w in summaries)
                    head = image.crop((0, 0, image.width, int(page.height * .19 * 1.8)))
                    row = image.crop((0, int((y-7)*1.8), image.width, int((y+23)*1.8)))
                    card = Image.new("RGB", (image.width, head.height + row.height + 35), "white")
                    ImageDraw.Draw(card).text((10, 8), f"{filename} PDF page {pno}", fill="black")
                    card.paste(head, (0, 30))
                    card.paste(row, (0, head.height+30))
                    card.thumbnail((1250, 460))
                    cards.append(card)
                checks.append({"source_file": filename, "pdf_page": int(pno),
                               "monthly_rows": len(page_rows), "independent_pdf_engine_equal": True})
        print(filename, "verified", flush=True)
    for offset in range(0, len(cards), 4):
        part = cards[offset:offset+4]
        contact = Image.new("RGB", (max(i.width for i in part), sum(i.height for i in part)), "white")
        y = 0
        for card in part:
            contact.paste(card, (0, y))
            y += card.height
        contact.save(QA / f"monthly_controls_{offset//4+1:02d}.png")
    for row in frame.itertuples():
        expected = row.discharge_m3_s * calendar.monthrange(row.year, row.month)[1] * 86400 / 1e9
        np.testing.assert_allclose(row.volume_km3, expected, atol=1e-10, rtol=0, equal_nan=True)
    manifest = json.loads((DATA / "source_manifest.json").read_text())
    for entry in manifest:
        actual = hashlib.sha256((DATA / "sources" / entry["filename"]).read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise AssertionError(entry["filename"])
    result = {"pdf_checks": checks, "all_source_hashes_match": True,
              "all_monthly_unit_conversions_match": True,
              "method": "Poppler source extraction checked independently using pdfminer/pdfplumber",
              "source_csv_sha256": hashlib.sha256((DATA / "monthly_observations.csv").read_bytes()).hexdigest()}
    (DATA / "extraction_checks.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()

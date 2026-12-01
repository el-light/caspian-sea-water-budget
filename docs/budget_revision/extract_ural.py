"""Extract published Ural monthly means and annual controls without inventing gaps.

Input PDFs are immutable. Monthly volumes use actual Gregorian month lengths.
Printed annual volumes are retained independently for source reconciliation.
This extractor never accesses GRDC or fits a model.
"""
from __future__ import annotations

import calendar
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/validation/ural_kazhydromet_20261104"
POPPLER = Path("/Users/elnur-h/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/poppler/bin/pdftotext")
STATIONS = {"kushum": ("Кушум", 19072), "makhambet": ("Махамбет", 19801)}


def pages(filename):
    target = DATA / "extracted_text" / (Path(filename).stem + ".txt")
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        subprocess.run([str(POPPLER), "-layout", str(DATA / "sources" / filename), str(target)], check=True)
    return target.read_text().split("\f")


def numeric(token):
    token = token.strip().replace(",", ".")
    if token in ("-", "–", "—"):
        return np.nan
    if token == "нб":
        return 0.0
    if not re.fullmatch(r"\(?\d+(?:\.\d+)?\)?", token):
        raise ValueError(f"Unrecognized discharge token: {token!r}")
    return float(token.strip("()"))


def add_months(rows, station, year, tokens, filename, page, table):
    if len(tokens) != 12:
        raise ValueError(f"Expected 12 months: {filename}:{page}:{tokens}")
    for month, token in enumerate(tokens, 1):
        q = numeric(token)
        rows.append({"station": station, "station_code": STATIONS[station][1],
                     "year": year, "month": month, "date": f"{year}-{month:02d}-01",
                     "discharge_m3_s": q, "volume_km3": q * calendar.monthrange(year, month)[1] * 86400 / 1e9,
                     "source_token": token, "source_file": filename, "pdf_page": page,
                     "table": table,
                     "flag": "missing" if not np.isfinite(q) else "approximate_parentheses" if "(" in token else "published_monthly_mean"})


def monthly_annual_page(text, station):
    label, code = STATIONS[station]
    # Do not confuse Ural at Kushum with the separately coded Kushum canal.
    river_heading = re.search(r"р\s*\.\s*Урал\s*[–−-]\s*(?:с\.|пос\.)\s*" + label, text)
    return bool(river_heading and re.search(r"W\s*=", text) and re.search(r"[Рр][Аа][Сс][Хх][Оо][Дд]", text))


def extract():
    manifest = json.loads((DATA / "source_manifest.json").read_text())
    monthly, annual, notes, selected_pages = [], [], [], []
    multi = "ural_1991_2000.pdf"
    pp = pages(multi)
    active = None
    for pno in (52, 53):
        for line in pp[pno-1].splitlines():
            if "р. Урал" in line:
                active = next((k for k, (label, _) in STATIONS.items() if label in line), None)
            tokens = line.split()
            if active and len(tokens) == 13 and re.fullmatch(r"199\d|2000", tokens[0]):
                add_months(monthly, active, int(tokens[0]), tokens[1:], multi, pno, "1.3a")
        selected_pages.append({"source_file": multi, "pdf_page": pno, "role": "monthly_discharge"})
    for pno, station in ((68, "kushum"), (69, "makhambet")):
        block = pp[pno-1].split(STATIONS[station][0] + "*")[1]
        for line in block.splitlines():
            tok = line.split()
            if tok and re.fullmatch(r"199\d|2000", tok[0]) and len(tok) >= 5:
                annual.append({"station": station, "year": int(tok[0]), "printed_volume_km3": numeric(tok[4])/1000,
                               "source_file": multi, "pdf_page": pno, "table": "1.3b",
                               "source_token": tok[4], "printed_unit": "million m3",
                               "flag": "origin_unresolved_monthly_gaps" if station == "kushum" and tok[0] == "1999" else "published_annual_volume"})
            elif tok and tok[0].lower() in ("средний", "средн."):
                break
        selected_pages.append({"source_file": multi, "pdf_page": pno, "role": "annual_discharge"})
    selected_pages.append({"source_file": multi, "pdf_page": 49, "role": "table_legend_asterisk"})
    notes.append({"source_file": multi, "pdf_page": 49, "text": pp[48]})
    failures = []
    for source in manifest:
        name = source["filename"]
        if name == multi:
            continue
        year = int(Path(name).stem.split("_")[1])
        found = []
        for pno, text in enumerate(pages(name), 1):
            if ("Пояснен" in text or "ПОЯСНЕН" in text or "Исправлен" in text) and ("Кушум" in text or "Махамбет" in text):
                notes.append({"source_file": name, "pdf_page": pno, "text": text})
                selected_pages.append({"source_file": name, "pdf_page": pno, "role": "station_notes_or_errata"})
            for station in STATIONS:
                if not monthly_annual_page(text, station):
                    continue
                # A yearbook can print delayed observations for a preceding
                # year. Do not label these with the year of the PDF filename.
                heading_years = re.findall(r"\b((?:19|20)\d{2})\s*г\.", text[:350])
                if heading_years and int(heading_years[0]) != year:
                    selected_pages.append({"source_file": name, "pdf_page": pno,
                                           "role": "prior_year_reprint_not_selected"})
                    continue
                found.append(station)
                selected_pages.append({"source_file": name, "pdf_page": pno, "role": station + "_discharge"})
                lines = [l for l in text.splitlines() if re.match(r"\s*Средн\.?\s", l)]
                candidates = [re.sub(r"^\s*Средн\.?\s*", "", l).split() for l in lines]
                candidates = [c for c in candidates if len(c) == 12]
                if len(candidates) != 1:
                    failures.append({"source_file": name, "pdf_page": pno, "station": station, "candidates": candidates, "lines": lines})
                    continue
                # The multiyear release supersedes duplicate 1999 monthly rows.
                if year != 1999:
                    add_months(monthly, station, year, candidates[0], name, pno, "1.3")
                match = re.search(r"W\s*=\s*([\d.,]+|-)\s*([^=\n]*?)(?=\s+[MМ]\s*=)", text)
                if match:
                    token, unit = match.groups()
                    value = numeric(token)
                    if "млн" in unit:
                        value /= 1000
                    elif np.isfinite(value) and not ("км" in unit or "куб.км" in unit):
                        raise ValueError(f"Unrecognized volume unit {name}:{pno}: {unit}")
                    annual.append({"station": station, "year": year, "printed_volume_km3": value,
                                   "source_file": name, "pdf_page": pno, "table": "1.3", "source_token": token,
                                   "printed_unit": unit.strip(), "flag": "missing" if not np.isfinite(value) else "published_annual_volume"})
        print(name, "discharge pages:", found, flush=True)
    (DATA / "extraction_failures.json").write_text(json.dumps(failures, indent=2, ensure_ascii=False)+"\n")
    (DATA / "source_page_register.json").write_text(json.dumps(selected_pages, indent=2, ensure_ascii=False)+"\n")
    (DATA / "source_notes.json").write_text(json.dumps(notes, indent=2, ensure_ascii=False)+"\n")
    if failures:
        raise ValueError(f"Unresolved monthly rows: {len(failures)}; inspect extraction_failures.json")
    monthly = pd.DataFrame(monthly).sort_values(["station", "year", "month"])
    if monthly.duplicated(["station", "year", "month"]).any():
        raise ValueError("Duplicate monthly station records")
    monthly["quality_note"] = ""
    monthly["quality_source_file"] = ""
    monthly["quality_pdf_page"] = np.nan
    monthly["admitted"] = monthly.volume_km3.notna()
    for note in json.loads((DATA / "quality_notes.json").read_text()):
        mask = monthly.station.eq(note["station"]) & monthly.year.eq(note["year"]) & monthly.month.isin(note["months"])
        monthly.loc[mask, "flag"] = note["flag"]
        monthly.loc[mask, "quality_note"] = note["note"]
        monthly.loc[mask, "quality_source_file"] = note["source_file"]
        monthly.loc[mask, "quality_pdf_page"] = note["pdf_page"]
        if "excluded" in note["flag"]:
            monthly.loc[mask, "admitted"] = False
    annual = pd.DataFrame(annual).sort_values(["station", "year", "source_file"])
    monthly.to_csv(DATA / "monthly_observations.csv", index=False, float_format="%.12g")
    annual.to_csv(DATA / "annual_published_controls.csv", index=False, float_format="%.12g")
    print("Extracted", len(monthly), "monthly rows and", len(annual), "annual controls", flush=True)


if __name__ == "__main__":
    extract()

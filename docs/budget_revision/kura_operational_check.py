"""Compare the v6 Kura extension with operational Surra reports, July-December 2024.

The archived meteo.az bulletins give dated operational discharges, not
quality-controlled daily means, for part of half a year. They check the mean
bias of the extension on these months only; they do not validate the
2018-2024 series or the scaling factor, and are never budget input.
Usage: python -B docs/budget_revision/kura_operational_check.py
"""
import html
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "data/validation/kura_search_20261105/sources"
OUT = ROOT / "output/kura_operational_check_20261105"
MASTER = ROOT / "output/era5_land_correction_20261025/input_correction_only/caspian_master_monthly_dataset.csv"
FACTORS = ROOT / "output/budget_revision_20261105_v6/kura_extension_parameters.csv"
BLOCK = re.compile(r'<a class="collapse-btn"[^>]*>\s*(\d{1,2}\.\d{1,2}\.\d{4})\s*</a>(.*?)(?=<a class="collapse-btn"|\Z)', re.S)
INLINE = re.compile(r"</?(?:span|strong|b|i|em|u|sup|sub|font)\b[^>]*>", re.I)


def clean(fragment):
    text = re.sub(r"<[^>]+>", " ", INLINE.sub("", fragment))
    return re.sub(r"\s+", " ", html.unescape(text))


def surra_discharge(text):
    """Discharge in the Kür-Surra sentence, or None when the bulletin omits it."""
    match = re.search(r"Kür-Surra məntəqəsində", text)
    if not match:
        return None
    sentence = re.split(r"\.\s", text[match.end():], maxsplit=1)[0]
    value = re.search(r"su sərfi (\d+)", sentence)
    return int(value.group(1)) if value else None


def reports(pages):
    rows = []
    for page in pages:
        for date, block in BLOCK.findall(page.read_text(encoding="utf-8")):
            text = clean(block)
            if "Kür-Surra" in text:
                rows.append({"date": pd.to_datetime(date, format="%d.%m.%Y"), "discharge_m3s": surra_discharge(text)})
    frame = pd.DataFrame(rows).drop_duplicates().sort_values("date")
    if frame.date.duplicated().any():
        raise ValueError("Conflicting reports for one date")
    return frame


def compare(daily, proxy, observed, factors):
    valid = daily.dropna(subset=["discharge_m3s"]).assign(month=lambda d: d.date.dt.to_period("M"))
    table = valid.groupby("month").discharge_m3s.agg(reports="size", operational_mean_m3s="mean")
    for variant, factor in factors.items():
        table[variant.replace("observations_", "") + "_m3s"] = proxy.reindex(table.index) * factor
    for a, b in ((1993, 2002), (2013, 2017)):
        clim = observed[str(a):str(b)].groupby(observed[str(a):str(b)].index.month).mean()
        table[f"observed_{a}_{b}_same_month_m3s"] = clim.reindex(table.index.month).to_numpy()
    summary = pd.DataFrame({"mean_of_monthly_means": table.mean(),
                            "report_weighted": table.mul(table.reports, axis=0).sum() / table.reports.sum()}).T
    summary["reports"] = len(valid)
    return pd.concat([table.rename(index=str), summary]).round(2)


def main():
    daily = reports(sorted(SOURCES.glob("meteo_2024*.html")))
    master = pd.read_csv(MASTER, index_col=0, parse_dates=True)
    seconds = master.index.days_in_month * 86400 / 1e9
    proxy = (master.inflow_kura_aras_km3_calibrated_proxy / seconds).to_period("M")
    observed = (master.grdc_kura_aras_surra_km3_month / seconds).to_period("M")
    table = compare(daily, proxy, observed, pd.read_csv(FACTORS, index_col=0).factor)
    OUT.mkdir(exist_ok=True)
    daily.to_csv(OUT / "surra_operational_reports_2024.csv", index=False, date_format="%Y-%m-%d")
    table.to_csv(OUT / "surra_operational_2024_check.csv", index_label="month")
    print(f"{daily.discharge_m3s.notna().sum()} dated discharges, {daily.discharge_m3s.isna().sum()} reports without a value, "
          f"{daily.date.min():%d %b} to {daily.date.max():%d %b %Y}")
    print(table.to_string())


if __name__ == "__main__":
    main()

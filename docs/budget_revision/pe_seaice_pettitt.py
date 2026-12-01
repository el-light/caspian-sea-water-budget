"""Is the 2009/10 over-sea P−E shift an artifact of the missing ERA5 sea ice (late 2007–2013)?

Pettitt tests, as in Table S6, on the other P−E products and on ERA5 without the
ice season. Reads the frozen v7 atmospheric series; changes nothing in v6 or v7.

Run with ds Python: python -B docs/budget_revision/pe_seaice_pettitt.py --out output/pe_seaice_pettitt_20261108
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from docs.budget_revision import rebuild as b
from docs.budget_revision.secondary_statistics import pettitt

V7 = ROOT / "output/budget_revision_20261107_v7"
SECONDARY = ROOT / "output/manuscript_secondary_20261106_v6"
SEED = 20261105
PRODUCTS = {"era5": "ERA5", "merra2": "MERRA-2", "gpcp_era5_evap": "GPCP P, ERA5 E", "gpcp_merra2_evap": "GPCP P, MERRA-2 E"}
ICE_SEASONS = {"without_dec_mar": (12, 1, 2, 3), "without_nov_mar": (11, 12, 1, 2, 3)}
MISSING_ICE = range(2007, 2014)


def shift(y, labels, block):
    r = pettitt(np.asarray(y, float), block=block, seed=SEED)
    return {"last_before": labels[r["split_index"] - 1], "first_after": labels[r["split_index"]],
            "p_block": r["p_block"], "block_length": block, "n": len(y)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    if out.exists():
        raise FileExistsError(out)

    atm = pd.read_csv(V7 / "atmospheric_monthly.csv", index_col=0, parse_dates=True).loc["1993":"2024"]
    atm = atm.rename(columns=lambda c: c.removesuffix("_km3_month"))[list(PRODUCTS)]
    budget = pd.read_csv(V7 / "budget_monthly.csv", index_col=0, parse_dates=True).sea_pe_km3_month.loc["1993":"2024"]
    assert np.allclose(atm.era5, budget, atol=1e-6), "ERA5 is not the budget P−E"
    atm["era5"] = budget  # the series Table S6 was computed from

    rows = []
    for key, name in PRODUCTS.items():
        m = atm[key]
        annual = b.annual(m)
        deseason = m - m.groupby(m.index.month).transform("mean")
        for form, y, labels, blocks in (("annual", annual, [str(v) for v in annual.index], (3, 2, 5)),
                                        ("deseasonalized_monthly", deseason, [f"{v:%Y-%m}" for v in deseason.index], (24, 12, 36))):
            for block in blocks:
                rows.append({"series": name, "months": "all", "form": form, **shift(y, labels, block)})
    for case, months in ICE_SEASONS.items():
        m = atm.era5[~atm.era5.index.month.isin(months)]
        y = m.groupby(m.index.year).sum()
        for block in (3, 2, 5):
            rows.append({"series": "ERA5", "months": case, "form": "annual", **shift(y, [str(v) for v in y.index], block)})
    tests = pd.DataFrame(rows)

    # Table S6 reproduction for the ERA5 rows.
    s6 = pd.read_csv(SECONDARY / "pettitt.csv").query("component == 'sea_pe'")
    for r in tests.query("series == 'ERA5' and months == 'all'").itertuples():
        ref = s6.query("form == @r.form and block_length == @r.block_length").iloc[0]
        assert (ref.last_before, ref.first_after) == (r.last_before, r.first_after) and np.isclose(ref.p_block, r.p_block), r

    # Does ERA5 depart from MERRA-2 in the missing-ice years, and in which months?
    diff = atm.era5 - atm.merra2
    winter = diff.index.month.isin(ICE_SEASONS["without_dec_mar"])
    yearly = pd.DataFrame({"dec_mar": diff[winter].groupby(diff[winter].index.year).sum(),
                           "apr_nov": diff[~winter].groupby(diff[~winter].index.year).sum()})
    inside = yearly.index.isin(MISSING_ICE)
    contrast = pd.DataFrame({"missing_ice_2007_2013": yearly[inside].mean(), "other_years": yearly[~inside].mean()})
    contrast["difference"] = contrast.missing_ice_2007_2013 - contrast.other_years

    out.mkdir(parents=True)
    tests.to_csv(out / "pettitt_pe_products.csv", index=False)
    yearly.to_csv(out / "era5_minus_merra2_by_season.csv", index_label="year")
    primary = tests[tests.block_length.isin([3, 24])].set_index(["series", "months", "form"])
    lines = ["# Over-sea P−E shift and the missing ERA5 sea ice", "",
             "Pettitt location-shift tests on 1993–2024 over-sea P−E (km³), primary blocks (3 years, 24 months), as in Table S6. "
             "ERA5 rows reproduce Table S6. Exploratory p-values, not adjusted for multiple comparisons.", "",
             "| Series | Months | Form | Split | p (block) | p range over blocks |", "|---|---|---|---|---:|---:|"]
    for (series, months, form), r in primary.iterrows():
        p = tests.query("series == @series and months == @months and form == @form").p_block
        lines.append(f"| {series} | {months} | {form} | {r.last_before}/{r.first_after[-2:]} | {r.p_block:.4f} | {p.min():.4f}–{p.max():.4f} |")
    lines += ["", "ERA5 minus MERRA-2 P−E, mean annual sum (km³/yr):", "",
              "| Months | 2007–2013 | Other years | Difference |", "|---|---:|---:|---:|"]
    for months, r in contrast.iterrows():
        lines.append(f"| {months} | {r.missing_ice_2007_2013:+.2f} | {r.other_years:+.2f} | {r.difference:+.2f} |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    (out / "checks.json").write_text(json.dumps({"era5_reproduces_table_s6": True, "era5_equals_budget_pe": True}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read-only, standard-library verification of exported experiment results.

Does not import the experiment or its numerical libraries. Independently fits
with statistics.linear_regression, aggregates raw monthly inputs, and checks
the development/terminal/final predictions and headline annual statistics.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/volga_alternative_methodology"
Q = "volga_discharge_km3_month"
R = "runoff_volga_km3_proxy"
SAVED = "inflow_volga_km3_calibrated_proxy"
METHODS = ("monthly_ols", "annual_ols", "annual_recent15", "monthly_anomaly", "annual_climatology")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def close(actual, expected, tolerance=2e-7):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance):
        raise AssertionError((actual, expected))


def main():
    master = read(ROOT / "output/caspian_master_monthly_dataset.csv")
    monthly = {}
    for row in master:
        year, month = map(int, row["date"].split("-")[:2])
        if (year, month) in monthly:
            raise AssertionError("Duplicate source month")
        monthly[year, month] = row
    annual = {}
    for year in range(1979, 2027):
        rows = [monthly.get((year, month)) for month in range(1, 13)]
        if any(row is None for row in rows):
            continue
        annual[year] = {c: math.fsum(float(row[c]) for row in rows)
                        for c in (Q, R, SAVED) if all(row[c] for row in rows)}

    def independent_fit(method, cutoff):
        first = cutoff - 14 if method == "annual_recent15" else 1979
        years = [y for y in annual if first <= y <= cutoff and Q in annual[y] and R in annual[y]]
        if method == "annual_climatology":
            return {"slope": 0., "intercepts": {0: st.mean(annual[y][Q] for y in years)}}
        if method.startswith("annual_"):
            fit = st.linear_regression([annual[y][R] for y in years], [annual[y][Q] for y in years])
            return {"slope": fit.slope, "intercepts": {0: fit.intercept}}
        pairs = [(m, float(monthly[y, m][R]), float(monthly[y, m][Q]))
                 for y in years for m in range(1, 13)]
        if method == "monthly_ols":
            fit = st.linear_regression([p[1] for p in pairs], [p[2] for p in pairs])
            return {"slope": fit.slope, "intercepts": {m: fit.intercept for m in range(1, 13)}}
        xm = {m: st.mean(p[1] for p in pairs if p[0] == m) for m in range(1, 13)}
        ym = {m: st.mean(p[2] for p in pairs if p[0] == m) for m in range(1, 13)}
        slope = st.linear_regression([p[1] - xm[p[0]] for p in pairs],
                                     [p[2] - ym[p[0]] for p in pairs]).slope
        return {"slope": slope, "intercepts": {m: ym[m] - slope * xm[m] for m in range(1, 13)}}

    def predict(model, year):
        ints, beta = model["intercepts"], model["slope"]
        if 0 in ints:
            return max(0., ints[0] + beta * annual[year][R])
        return math.fsum(max(0., ints[m] + beta * float(monthly[year, m][R])) for m in range(1, 13))

    checked = 0
    for filename in ("development_predictions.csv", "terminal_predictions.csv"):
        for row in read(OUT / filename):
            year, cutoff = int(row["year"]), int(row["train_cutoff"])
            if cutoff >= year:
                raise AssertionError("Train/test overlap")
            close(row["observed_km3_year"], annual[year][Q])
            close(row["predicted_km3_year"], predict(independent_fit(row["method"], cutoff), year))
            checked += 1
    recon = {int(row["year"]): row for row in read(OUT / "annual_reconstructions.csv")}
    for method in METHODS:
        model = independent_fit(method, 2010)
        for year in range(1979, 2026):
            if method == "monthly_ols":
                close(recon[year][method], annual[year][SAVED])
                close(recon[year][method], predict(model, year), tolerance=1e-5)
            else:
                close(recon[year][method], predict(model, year))
        if recon[2026][method] != "":
            raise AssertionError("Partial 2026 represented as annual total")

    dev = read(OUT / "development_predictions.csv")
    score = {}
    for method in METHODS:
        rows = [r for r in dev if r["method"] == method]
        score[method] = math.sqrt(st.mean((float(r["predicted_km3_year"]) - float(r["observed_km3_year"])) ** 2 for r in rows))
    for row in read(OUT / "development_scores.csv"):
        close(row["rmse_km3_year"], score[row["method"]])
    audit = json.loads((OUT / "audit.json").read_text())
    if min(METHODS, key=score.get) != audit["selected_method"]:
        raise AssertionError("Incorrect selection")

    published = read(ROOT / "output/volga_post2010_validation/published_annual_digitized.csv")
    years = [int(row["year"]) for row in published]
    observed = [float(row["observed_km3_year"]) for row in published]
    for row in read(OUT / "post2010_metrics.csv"):
        pred = [float(recon[y][row["method"]]) for y in years]
        err = [p - o for p, o in zip(pred, observed)]
        close(row["predicted_mean_km3_year"], st.mean(pred))
        close(row["observed_mean_km3_year"], st.mean(observed))
        close(row["bias_km3_year"], st.mean(err))
        close(row["rmse_km3_year"], math.sqrt(st.mean(e ** 2 for e in err)))
        close(row["centered_rmse_km3_year"], st.pstdev(err))
        close(row["trend_difference_km3_year_per_year"], st.linear_regression(years, err).slope)
        if row["pearson_r"]:
            close(row["pearson_r"], st.correlation(pred, observed))
    for row in read(OUT / "epoch_changes.csv"):
        method = row["method"]
        base = st.mean(float(recon[y][method]) for y in range(1993, 2003))
        recent = st.mean(float(recon[y][method]) for y in range(2018, 2026))
        close(row["baseline_1993_2002_km3_year"], base)
        close(row["recent_2018_2025_km3_year"], recent)
        close(row["delta_recent_minus_baseline_km3_year"], recent - base)

    for row in read(OUT / "prediction_range_and_clipping.csv"):
        year = int(row["year"])
        if year == 2023 and row["outside_training_annual_runoff_range"] != "True":
            raise AssertionError("Dry 2023 extrapolation not flagged")
    for name, expected in audit["frozen_input_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise AssertionError(f"Modified protected file: {name}")
    for name, expected in audit["output_sha256"].items():
        if hashlib.sha256((OUT / name).read_bytes()).hexdigest() != expected:
            raise AssertionError(f"Output changed after audit: {name}")
    print(f"Independent verification passed: {checked} historical test predictions, "
          "235 complete annual model predictions, selection, literature metrics, "
          "epoch changes, 2023 range flags, and protected-file/output hashes.")


if __name__ == "__main__":
    main()

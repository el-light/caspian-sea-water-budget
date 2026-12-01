#!/usr/bin/env python3
"""Read-only stdlib verification, independent of both experiment modules."""
import calendar
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/volga_robustness_review"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def near(actual, expected, tolerance=1e-7):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance):
        raise AssertionError((actual, expected))


def annuals(rows, column):
    groups = {}
    for row in rows:
        y, m = map(int, row["date"].split("-")[:2])
        if m in groups.setdefault(y, {}):
            raise AssertionError("Duplicate month")
        groups[y][m] = float(row[column]) if row[column] else None
    return {y: math.fsum(ms.values()) for y, ms in groups.items()
            if set(ms) == set(range(1, 13)) and all(v is not None for v in ms.values())}


def verify_metrics(row, years, obs, pred):
    e = [p-o for p, o in zip(pred, obs)]
    near(row["n_years"], len(years))
    near(row["observed_mean_km3_year"], st.mean(obs))
    near(row["predicted_mean_km3_year"], st.mean(pred))
    near(row["bias_km3_year"], st.mean(e))
    near(row["rmse_km3_year"], math.sqrt(st.mean(v*v for v in e)))
    near(row["centered_rmse_km3_year"], st.pstdev(e))
    near(row["trend_difference_km3_year_per_year"], st.linear_regression(years, e).slope)
    if row["pearson_r"]:
        near(row["pearson_r"], st.correlation(obs, pred))


def main():
    audit = json.loads((OUT / "audit.json").read_text())
    for group in ["protected_sha256", "native_sha256", "other_input_sha256"]:
        for path, expected in audit[group].items():
            if digest(ROOT / path) != expected:
                raise AssertionError(f"Input changed: {path}")
    for path, expected in audit["output_sha256"].items():
        if digest(OUT / path) != expected:
            raise AssertionError(f"Output changed: {path}")
    master = read(ROOT / "output/caspian_master_monthly_dataset.csv")
    observed = annuals(master, "volga_discharge_km3_month")
    era = annuals(master, "runoff_volga_km3_proxy")
    saved = annuals(master, "inflow_volga_km3_calibrated_proxy")
    gl_rows = read(OUT / "gldas_corrected_monthly.csv")
    area = audit["gldas_extraction"]["area_km2"]
    missing = []
    for row in gl_rows:
        y, m = map(int, row["date"].split("-")[:2])
        if row["Qs_acc"] and row["Qsb_acc"]:
            mm = (float(row["Qs_acc"])+float(row["Qsb_acc"]))*8*calendar.monthrange(y, m)[1]
            near(row["runoff_mm_month"], mm, 3e-8)
            near(row["runoff_km3_month"], mm*area/1e6, 5e-8)
        else:
            missing.append((y, m))
            if row["runoff_km3_month"] or row["runoff_mm_month"]:
                raise AssertionError("Missing month filled")
    if missing != [(2015, 9), (2025, 2)]:
        raise AssertionError(missing)
    gl = annuals(gl_rows, "runoff_km3_month")
    if set(range(2000, 2026))-set(gl) != {2015, 2025}:
        raise AssertionError("Incomplete years annualized")
    raw = {"era5_matched": era, "gldas_matched": gl, "climatology_matched": era}

    def fitted(source, cutoff):
        ys = list(range(2000, cutoff+1))
        if source == "climatology_matched":
            return 0., st.mean(observed[y] for y in ys)
        f = st.linear_regression([raw[source][y] for y in ys], [observed[y] for y in ys])
        return f.slope, f.intercept

    def predict(source, cutoff, year):
        b, a = fitted(source, cutoff)
        return max(0., a+b*raw[source][year])

    exported = {int(r["year"]): r for r in read(OUT / "product_annual_predictions.csv")}
    checked = 0
    for source in raw:
        for y in range(2000, 2026):
            if y not in raw[source]:
                if exported[y][source]:
                    raise AssertionError("Missing product year filled")
                continue
            near(exported[y][source], predict(source, 2010, y))
            checked += 1
    for r in read(OUT / "product_historical_predictions.csv"):
        y = int(r["year"])
        near(r["prediction"], predict(r["source"], 2004, y))
        near(r["observed"], observed[y])
        checked += 1
    lit = {int(r["year"]): float(r["observed_km3_year"]) for r in read(ROOT / "output/volga_post2010_validation/published_annual_digitized.csv")}
    for r in read(OUT / "product_metrics.csv"):
        source = r["source"]
        if r["evaluation"] == "2005-2010":
            years = list(range(2005, 2011))
            obs = [observed[y] for y in years]
            pred = [predict(source, 2004, y) for y in years]
        else:
            years = [y for y in range(2011, 2021) if y != 2015]
            obs = [lit[y] for y in years]
            pred = [saved[y] if source == "original_frozen" else predict(source, 2010, y) for y in years]
        verify_metrics(r, years, obs, pred)
    for r in read(OUT / "product_epoch_changes.csv"):
        if r["recent"] == "2018-2025":
            if r["change_km3_year"]:
                raise AssertionError("Unavailable common contrast filled")
            continue
        source = r["source"]
        def value(y):
            return saved[y] if source == "original_frozen" else predict(source, 2010, y)
        near(r["change_km3_year"], st.mean(value(y) for y in range(2018, 2025))-
             st.mean(value(y) for y in range(2000, 2011)))
    lp = read(OUT / "long_horizon_predictions.csv")
    month = {tuple(map(int, r["date"].split("-")[:2])): r for r in master}
    training = [(m, float(month[y, m]["runoff_volga_km3_proxy"]),
                 float(month[y, m]["volga_discharge_km3_month"]))
                for y in range(1979, 1990) for m in range(1, 13)]
    means_r = {m: st.mean(p[1] for p in training if p[0] == m) for m in range(1, 13)}
    means_q = {m: st.mean(p[2] for p in training if p[0] == m) for m in range(1, 13)}
    anomaly_b = st.linear_regression([p[1]-means_r[p[0]] for p in training],
                                     [p[2]-means_q[p[0]] for p in training]).slope
    monthly_fit = st.linear_regression([p[1] for p in training], [p[2] for p in training])
    annual_fit = st.linear_regression([era[y] for y in range(1979, 1990)],
                                     [observed[y] for y in range(1979, 1990)])
    for r in lp:
        y, method = int(r["year"]), r["method"]
        near(r["observed_km3_year"], observed[y])
        if method == "annual_climatology":
            expected = st.mean(observed[t] for t in range(1979, 1990))
        elif method in ["annual_ols", "annual_recent15"]:
            expected = max(0., annual_fit.intercept+annual_fit.slope*era[y])
        else:
            expected = 0.
            for m in range(1, 13):
                x = float(month[y, m]["runoff_volga_km3_proxy"])
                q = (monthly_fit.intercept+monthly_fit.slope*x if method == "monthly_ols"
                     else means_q[m]+anomaly_b*(x-means_r[m]))
                expected += max(0., q)
        near(r["predicted_km3_year"], expected)
    for r in read(OUT / "long_horizon_metrics.csv"):
        p = [x for x in lp if x["method"] == r["method"]]
        ys = [int(x["year"]) for x in p]
        if ys != [y for y in range(1990, 2011) if y != 1991]:
            raise AssertionError("Wrong long-horizon support")
        verify_metrics(r, ys, [observed[y] for y in ys], [float(x["predicted_km3_year"]) for x in p])
    for r in read(OUT / "long_horizon_changes.csv"):
        p = {int(x["year"]): float(x["predicted_km3_year"]) for x in lp if x["method"] == r["method"]}
        old, new = [y for y in p if y < 2000], [y for y in p if y >= 2000]
        near(r["observed_change_km3_year"], st.mean(observed[y] for y in new)-st.mean(observed[y] for y in old))
        near(r["predicted_change_km3_year"], st.mean(p[y] for y in new)-st.mean(p[y] for y in old))
    print(f"Independent verification passed: {checked} product predictions, 310 monthly conversions, "
          "100 long-horizon predictions, matched-year metrics, period changes, and all file hashes.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Isolated source/transferability review. See its fixed protocol in docs/."""
from __future__ import annotations

import json
from pathlib import Path
import statistics

import numpy as np
import pandas as pd
import xarray as xr
from shapely import contains_xy

import experiment_volga_alternatives as previous
from build_caspian_optimized_pipeline import (
    basin_area_km2, gldas_accumulated_runoff_mm_month, read_geometry,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/volga_robustness_review"
DOCS = ROOT / "docs/volga_robustness_review"
POLYGON = ROOT / "data/volga/volgashp.shp"
SOURCES = ("era5_matched", "gldas_matched", "climatology_matched")
LABELS = {"era5_matched": "ERA5-Land, matched annual fit",
          "gldas_matched": "GLDAS, matched annual fit",
          "climatology_matched": "Training mean benchmark",
          "original_frozen": "Original ERA5-Land (1979-2010 fit)"}
NASA = "https://docserver.gesdisc.eosdis.nasa.gov/public/project/hydrology/README_GLDAS2.pdf"


def write_csv(df, name, index=False):
    df.to_csv(OUT / name, index=index, float_format="%.10f")


def protected_files():
    result = previous.check_frozen()
    for folder in ["output/volga_post2010_validation", "output/volga_alternative_methodology"]:
        for p in sorted((ROOT / folder).iterdir()):
            if p.is_file():
                result[str(p.relative_to(ROOT))] = previous.sha256(p)
    return result


def validate_native_metadata(ds):
    if ds.sizes.get("time") != 1:
        raise ValueError("One native monthly record required")
    if "monthly mean" not in ds.attrs.get("title", "").lower():
        raise ValueError("Expected a monthly-mean GLDAS product")
    acc = next((str(v) for k, v in ds.attrs.items() if k.startswith("acc defin")), "")
    if acc != "past 3-hour accumulation":
        raise ValueError(f"Unverified accumulation interval: {acc}")
    for key in ["Qs_acc", "Qsb_acc"]:
        if ds[key].attrs.get("units") != "kg m-2" or ds[key].attrs.get("cell_methods") != "time: mean":
            raise ValueError(f"Unverified units or aggregation for {key}")


def spatial_runoff_means(ds, polygon):
    """Joint land support, normalized cosine weights, no partial runoff sum."""
    west, south, east, north = polygon.bounds
    z = ds[["Qs_acc", "Qsb_acc"]].sel(lon=slice(west - .25, east + .25),
                                        lat=slice(south - .25, north + .25))
    lon, lat = np.meshgrid(z.lon.values, z.lat.values)
    mask = contains_xy(polygon, lon, lat)
    if not mask.any():
        raise ValueError("Empty basin mask")
    a, b = (z[k].isel(time=0).values.astype(float) for k in ["Qs_acc", "Qsb_acc"])
    if np.isinf(a[mask]).any() or np.isinf(b[mask]).any():
        raise ValueError("Infinite runoff")
    valid_a, valid_b = np.isfinite(a) & mask, np.isfinite(b) & mask
    if not np.array_equal(valid_a, valid_b):
        raise ValueError("Surface/subsurface runoff spatial supports differ")
    valid = valid_a & valid_b
    if not valid.any() or (a[valid] < 0).any() or (b[valid] < 0).any():
        raise ValueError("Missing or negative native runoff")
    weights = np.cos(np.deg2rad(lat))
    means = [float(np.sum(v[valid] * weights[valid]) / np.sum(weights[valid])) for v in [a, b]]
    coverage = float(weights[valid].sum() / weights[mask].sum())
    return means, coverage, mask, valid, z.lat.values, z.lon.values


def extract_gldas():
    original_files = list((ROOT / "data/gldas").glob("GLDAS_NOAH025_M.A*.021.nc4"))
    recovered_files = list((ROOT / "data/validation/volga_robustness").glob("GLDAS_NOAH025_M.A*.021.nc4"))
    files = sorted(original_files + recovered_files, key=lambda p: p.name)
    if len(files) != 310 or recovered_files:
        raise ValueError("Review the fixed missing-month protocol before adding new native data")
    polygon = read_geometry(POLYGON)
    area = basin_area_km2(POLYGON)
    rows, hashes = [], {}
    reference = None
    for n, path in enumerate(files):
        hashes[str(path.relative_to(ROOT))] = previous.sha256(path)
        with xr.open_dataset(path) as ds:
            validate_native_metadata(ds)
            date = pd.Timestamp(ds.time.values[0])
            if path.name.split(".A")[1][:6] != date.strftime("%Y%m") or date.day != 1:
                raise ValueError("Native date/file mismatch")
            means, coverage, mask, valid, lat, lon = spatial_runoff_means(ds, polygon)
            if reference is None:
                reference = (mask, valid, lat, lon)
            elif any(not np.array_equal(a, b) for a, b in zip(reference, (mask, valid, lat, lon))):
                raise ValueError("Changing native spatial support; investigate before comparing years")
            rows.append({"date": date, "Qs_acc": means[0], "Qsb_acc": means[1],
                         "valid_basin_weight_fraction": coverage,
                         "basin_center_cells": int(mask.sum()), "valid_land_cells": int(valid.sum())})
        if n % 52 == 0:
            print(f"Native GLDAS extraction: {n+1}/{len(files)} months", flush=True)
    raw = pd.DataFrame(rows).set_index("date")
    expected = pd.date_range("2000-01-01", "2025-12-01", freq="MS", name="date")
    missing_months = expected.difference(raw.index)
    if raw.index.duplicated().any() or missing_months.strftime("%Y-%m").tolist() != ["2015-09", "2025-02"]:
        raise ValueError("Unexpected native GLDAS monthly coverage")
    raw["native_file_present"] = True
    raw = raw.reindex(expected)
    raw["native_file_present"] = raw.native_file_present.eq(True)
    raw["runoff_mm_month"] = gldas_accumulated_runoff_mm_month(raw)
    raw["runoff_km3_month"] = raw.runoff_mm_month * area * 1e-6
    archived = pd.read_csv(ROOT / "data/gldas/gldas_volga_monthly.csv", parse_dates=["date"]).set_index("date")
    if archived.index.duplicated().any() or not archived.index.isin(raw.index).all():
        raise ValueError("Archived/native GLDAS months disagree")
    if not archived.index.equals(raw.index[raw.native_file_present]):
        raise ValueError("Archived/native available months disagree")
    diff = raw.loc[archived.index, ["Qs_acc", "Qsb_acc"]] - archived[["Qs_acc", "Qsb_acc"]]
    raw["archived_Qs_abs_difference"] = diff.Qs_acc.abs()
    raw["archived_Qsb_abs_difference"] = diff.Qsb_acc.abs()
    # CSV precision is 1e-6. Larger discrepancies are recorded, not silently normalized.
    qa = {"area_km2": area, "native_months": len(files),
          "archived_months": len(archived), "missing_months": missing_months.strftime("%Y-%m").tolist(),
          "missing_file_retrieval": "NASA HTTPS GET returned 401; no authentication attempted or data filled",
          "valid_weight_fraction": float(raw.valid_basin_weight_fraction.iloc[0]),
          "basin_center_cells": int(raw.basin_center_cells.iloc[0]),
          "valid_land_cells": int(raw.valid_land_cells.iloc[0]),
          "archived_max_component_abs_difference": float(diff.abs().max().max()),
          "archived_agrees_within_1e_6": bool(diff.abs().max().max() <= 1e-6),
          "conversion": "(Qs_acc+Qsb_acc)*8*days_in_calendar_month",
          "spatial_support_constant": True, "native_units": "kg m-2 per 3-hour accumulation",
          "source": NASA}
    legacy_corrected = gldas_accumulated_runoff_mm_month(archived) * area * 1e-6
    raw["archived_corrected_runoff_km3_month"] = legacy_corrected
    legacy_ann = previous.annual_sum(legacy_corrected)
    native_ann = previous.annual_sum(raw.runoff_km3_month)
    qa["native_archived_corrected_annual_max_abs_km3"] = float((legacy_ann-native_ann).abs().max())
    return raw, hashes, qa


def matched_fit(annual, source, first, cutoff):
    if source not in SOURCES or cutoff > 2010 or first > cutoff:
        raise ValueError("Invalid historical calibration")
    # Matched common training support even for the climatology benchmark.
    train = annual.loc[first:cutoff, ["observed", "era5_runoff", "gldas_runoff"]]
    if len(train) != cutoff - first + 1 or train.isna().any().any():
        raise ValueError("Incomplete matched training period")
    if not np.isfinite(train.to_numpy()).all() or (train.to_numpy() < 0).any():
        raise ValueError("Invalid training data")
    if source == "climatology_matched":
        slope, intercept, col = 0., float(train.observed.mean()), "era5_runoff"
    else:
        col = "era5_runoff" if source == "era5_matched" else "gldas_runoff"
        slope, intercept = previous.linear_fit(train[col].values, train.observed.values)
        independent = statistics.linear_regression(train[col].tolist(), train.observed.tolist())
        np.testing.assert_allclose([slope, intercept], independent, rtol=0, atol=1e-9)
    return {"source": source, "first": first, "cutoff": cutoff, "n_train": len(train),
            "slope": slope, "intercept": intercept, "predictor": col,
            "train_min": float(train[col].min()), "train_max": float(train[col].max())}


def matched_predict(model, annual):
    raw = annual[model["predictor"]]
    unclip = model["intercept"] + model["slope"] * raw
    return pd.DataFrame({"prediction": unclip.clip(lower=0), "runoff": raw,
                         "complete_year": raw.notna(),
                         "clipped": (unclip < 0) & unclip.notna(),
                         "outside_range": ((raw < model["train_min"]) | (raw > model["train_max"]))
                                          if model["slope"] != 0 else False})


def verify_metrics(years, obs, pred):
    """Cross-check headline metrics with independent standard-library formulas."""
    met = previous.paired_metrics(years, obs, pred)
    years, obs, pred = list(map(int, years)), list(map(float, obs)), list(map(float, pred))
    errors = [p-o for p, o in zip(pred, obs)]
    other = {"bias_km3_year": statistics.mean(errors),
             "rmse_km3_year": statistics.mean(e*e for e in errors)**.5,
             "centered_rmse_km3_year": statistics.pstdev(errors),
             "trend_difference_km3_year_per_year": statistics.linear_regression(years, errors).slope}
    for key, val in other.items():
        np.testing.assert_allclose(met[key], val, atol=1e-9, rtol=0)
    return met


def paired_change(observed, predicted, baseline, recent):
    """Same observed years on both sides; absent observations remain absent."""
    pair = pd.concat([observed.rename("observed"), predicted.rename("predicted")], axis=1)
    pair = pair.loc[pair.observed.notna()]
    if pair.predicted.isna().any() or pair.index.duplicated().any():
        raise ValueError("Unmatched/duplicate years")
    groups = [pair.loc[a:b] for a, b in [baseline, recent]]
    if any(len(g) == 0 for g in groups):
        raise ValueError("No paired period data")
    old, new = groups
    od, pdiff = float(new.observed.mean()-old.observed.mean()), float(new.predicted.mean()-old.predicted.mean())
    return {"baseline_n": len(old), "recent_n": len(new),
            "observed_change_km3_year": od, "predicted_change_km3_year": pdiff,
            "change_error_km3_year": pdiff-od}


def historical_checks(monthly):
    met, predictions, models = previous.evaluate_window(monthly, 1989, 1990, 2010)
    changes = []
    obs = previous.annual_sum(monthly[previous.OBS]).loc[1990:2010]
    for method in previous.METHODS:
        p = predictions.loc[predictions.method == method].set_index("year")
        changes.append({"method": method, **paired_change(obs, p.predicted_km3_year,
                                                          (1990, 1999), (2000, 2010))})
        verify_metrics(p.index, p.observed_km3_year, p.predicted_km3_year)
    selected, scores, _, dev, _ = previous.select_development(monthly)
    rows = []
    for omitted in sorted(dev.train_cutoff.unique()):
        retained = dev.loc[dev.train_cutoff != omitted]
        ranks = []
        for method in previous.METHODS:
            p = retained.loc[retained.method == method]
            rmse = float(np.sqrt(np.mean((p.predicted_km3_year-p.observed_km3_year)**2)))
            ranks.append((method, rmse))
        ranks.sort(key=lambda x: x[1])
        for rank, (method, rmse) in enumerate(ranks, 1):
            rows.append({"omitted_train_cutoff": omitted, "method": method,
                         "rank": rank, "remaining_pooled_rmse_km3_year": rmse})
    return met, predictions, models, pd.DataFrame(changes), pd.DataFrame(rows), selected


def core_integrity_checks(monthly, area):
    """Recompute dimensional/accounting controls without writing the frozen master."""
    records = []
    def compare(name, a, b, tolerance):
        a, b = a.align(b, join="inner")
        if not a.isna().equals(b.isna()):
            raise AssertionError(f"Missingness mismatch: {name}")
        error = float((a-b).abs().max())
        if not np.isfinite(error) or error > tolerance:
            raise AssertionError(f"{name}: {error}")
        records.append({"check": name, "max_absolute_error": error, "tolerance": tolerance,
                        "n_valid": int(a.notna().sum()), "passed": True})
    obs = pd.read_csv(ROOT / "data/discharge/volga_discharge_monthly.csv", parse_dates=["date"]).set_index("date").volga_discharge_m3s
    obs = obs * obs.index.days_in_month * 86400 / 1e9
    compare("observed_m3s_to_monthly_km3", obs, monthly[previous.OBS], 1e-6)
    era = pd.read_csv(ROOT / "data/era5/volga_era5_land_monthly.csv", parse_dates=["date"]).set_index("date")
    raw = era[["surface_runoff_volga_mm", "subsurface_runoff_volga_mm"]].sum(axis=1, min_count=2)*area*1e-6
    compare("era5_runoff_mm_to_km3", raw, monthly[previous.RAW], 1e-6)
    names = [f"inflow_{b}_km3_best" for b in ["volga", "kura_aras", "ural", "terek", "sulak", "sefirdroor", "atrek", "emba"]]
    p = monthly.loc["1993-01-01":"2025-12-01"]
    if len(p) != 396 or p[names].isna().any().any():
        raise AssertionError("Missing basin-month in an attribution period")
    compare("all_eight_basins_match_saved_total", p[names].sum(axis=1, min_count=8), p.estimated_river_inflow_km3, 5e-6)
    compare("balance_equals_pe_plus_inflow", p.pe_sea_km3+p.estimated_river_inflow_km3, p.estimated_balance_km3, 2e-6)
    compare("residual_equals_storage_minus_balance", p.caspian_storage_change_km3-p.estimated_balance_km3, p.water_balance_residual_km3, 2e-6)
    for start, end in previous.EPOCHS:
        z = p.loc[f"{start}-01-01":f"{end}-12-01", "caspian_storage_change_km3"]
        boundary = monthly.loc[f"{end}-12-01", "caspian_volume_km3"] - monthly.loc[f"{start-1}-12-01", "caspian_volume_km3"]
        error = abs(float(z.sum(min_count=12*(end-start+1)))-boundary)
        if error > 1e-5:
            raise AssertionError("Storage endpoint mismatch")
        records.append({"check": f"storage_endpoints_{start}_{end}", "max_absolute_error": error,
                        "tolerance": 1e-5, "n_valid": len(z), "passed": True})
    return pd.DataFrame(records)


def compare_products(monthly, gldas):
    annual = pd.DataFrame({"observed": previous.annual_sum(monthly[previous.OBS]),
                           "era5_runoff": previous.annual_sum(monthly[previous.RAW]),
                           "gldas_runoff": previous.annual_sum(gldas.runoff_km3_month),
                           "original_frozen": previous.annual_sum(monthly[previous.ORIGINAL])}).loc[2000:2025]
    fits, metrics, historical, flags = [], [], [], []
    for source in SOURCES:
        model = matched_fit(annual, source, 2000, 2004)
        pred = matched_predict(model, annual).loc[2005:2010]
        observed = annual.loc[pred.index, "observed"]
        metrics.append({"source": source, "evaluation": "2005-2010", "train_first": 2000,
                        "train_cutoff": 2004, **verify_metrics(pred.index, observed, pred.prediction)})
        fits.append(model)
        for year in pred.index:
            historical.append({"source": source, "year": year, "observed": observed.loc[year],
                               "prediction": pred.loc[year, "prediction"]})
        model = matched_fit(annual, source, 2000, 2010)
        pred = matched_predict(model, annual)
        fits.append(model)
        annual[source] = pred.prediction
        flags.append(pred.reset_index().assign(source=source))
    # Open literature data only after all final coefficients are fixed.
    literature = pd.read_csv(ROOT / "output/volga_post2010_validation/published_annual_digitized.csv").set_index("year")
    if literature.index.tolist() != list(range(2011, 2021)):
        raise ValueError("Unexpected literature years")
    common_years = annual.loc[literature.index, ["era5_matched", "gldas_matched"]].dropna().index
    if common_years.tolist() != [y for y in range(2011, 2021) if y != 2015]:
        raise ValueError("Unexpected common validation years")
    for source in (*SOURCES, "original_frozen"):
        p = annual.loc[common_years, source]
        metrics.append({"source": source, "evaluation": "2011-2020", "train_first": 1979 if source == "original_frozen" else 2000,
                        "train_cutoff": 2010, "excluded_years": "2015",
                        **verify_metrics(p.index, literature.loc[common_years, "observed_km3_year"], p)})
    changes = []
    for source in (*SOURCES, "original_frozen"):
        base = previous.complete_mean(annual[source], 2000, 2010)
        for end in [2025, 2024]:
            # Planned full contrast unavailable on matched product support.
            # Do not compare seven GLDAS years to eight ERA5-Land years.
            recent = previous.complete_mean(annual[source], 2018, end) if end == 2024 else np.nan
            changes.append({"source": source, "baseline": "2000-2010", "recent": f"2018-{end}",
                            "status": "complete_common_period" if end == 2024 else "unavailable_GLDAS_2025_incomplete",
                            "baseline_km3_year": base, "recent_km3_year": recent,
                            "change_km3_year": recent-base})
    return annual, fits, pd.DataFrame(metrics), pd.DataFrame(historical), pd.concat(flags), pd.DataFrame(changes), literature


def archived_extraction_sensitivity(monthly, gldas, native_annual):
    other = native_annual.copy()
    other["gldas_runoff"] = previous.annual_sum(gldas.archived_corrected_runoff_km3_month)
    model = matched_fit(other, "gldas_matched", 2000, 2010)
    pred = matched_predict(model, other).prediction
    return {"max_prediction_difference_km3_year": float((pred-native_annual.gldas_matched).abs().max()),
            "archived_corrected_change_2018_2024_vs_2000_2010":
                previous.complete_mean(pred, 2018, 2024)-previous.complete_mean(pred, 2000, 2010)}


def figure(annual, literature, changes, long_changes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), layout="constrained")
    colors = {"original_frozen": "#a35423", "era5_matched": "#236c9b", "gldas_matched": "#00876a"}
    for source, color in colors.items():
        axes[0].plot(annual.index, annual[source], label=LABELS[source], color=color, lw=1.8)
    axes[0].plot(annual.index, annual.observed, "k.-", label="GRDC observations (to 2010)")
    axes[0].plot(literature.index, literature.observed_km3_year, "o--", color="#90478c", ms=4,
                 label="Published observations (digitized)")
    axes[0].axvline(2010.5, color="gray", ls=":")
    axes[0].set(title="Volga: matched 2000–2010 annual fits and original-model context", ylabel="Discharge (km³/year)")
    axes[0].legend(ncol=2, fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.10))
    axes[0].grid(alpha=.2)
    p = long_changes.set_index("method")
    names = list(previous.METHODS)
    vals = p.loc[names, "predicted_change_km3_year"]
    observed = float(p.observed_change_km3_year.iloc[0])
    axes[1].barh([previous.LABELS[m] for m in names], vals, color="#7893ab")
    axes[1].axvline(observed, color="black", ls="--", label=f"Observed change: {observed:+.1f}")
    axes[1].axvline(0, color="gray", lw=.7)
    axes[1].set(title="Long-horizon stress test: fit through 1989, no later refitting",
                xlabel="Mean(2000–2010) minus mean(1990–1999), paired years (km³/year)")
    axes[1].invert_yaxis()
    axes[1].legend(frameon=False, loc="lower left")
    axes[1].grid(axis="x", alpha=.2)
    axes[1].set_xlim(float(vals.min())-5, 2)
    for y, value in enumerate(vals):
        axes[1].annotate(f"{value:.1f}" if abs(value) > 1e-8 else "0.0", (value, y),
                         xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=9)
    fig.savefig(OUT / "robustness_comparison.png", dpi=180)
    plt.close(fig)


def table(df, cols):
    lines = ["| " + " | ".join(label for _, label in cols) + " |", "|" + "---|"*len(cols)]
    for _, row in df.iterrows():
        vals = []
        for key, _ in cols:
            val = row[key]
            if key == "source": val = LABELS[val]
            if key == "method": val = previous.LABELS[val]
            vals.append((f"{val:.2f}" if np.isfinite(val) else "n.a.") if isinstance(val, (float, np.floating)) else str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def report(qa, metrics, changes, long_metrics, long_changes, rankings, selected, flags):
    post = metrics.loc[metrics.evaluation == "2011-2020"]
    hist = metrics.loc[metrics.evaluation == "2005-2010"]
    wins = rankings.loc[rankings["rank"] == 1]
    complete_changes = changes.loc[changes.recent == "2018-2024"].set_index("source")
    body = f"""# Volga robustness review, 2026-10-18

## Conclusion

The previous arithmetic was reproduced. A confirmed GLDAS unit error was found
and fixed in the active pipeline code, but it was not the source of the primary
ERA5-Land Volga reconstruction. New product and long-horizon tests below are
retrospective diagnostics, not a basis for claiming error-free methodology or
selecting a new winner after seeing later observations.

The most important new result is **product disagreement**. With matched
2000–2010 annual calibration, the 2018–2024 minus 2000–2010 change is
**{complete_changes.loc['era5_matched', 'change_km3_year']:+.1f} km³/year for ERA5-Land**
but **{complete_changes.loc['gldas_matched', 'change_km3_year']:+.1f} for GLDAS**.
This does not prove GLDAS right or ERA5-Land wrong. It shows that the recent
change is not corroborated across these products on their available common
period. This shorter comparison cannot establish the paper's original contrast.

## Confirmed processing error and impact

The archived auxiliary `gldas_volga_runoff_mm_month` added monthly-mean three-hour
accumulations without converting them to monthly totals. Correct conversion is
(Qs_acc + Qsb_acc) * 8 * calendar days, a factor of 224–248 depending on month.
Missing one component also previously allowed an incomplete total. Both errors
are fixed in `gldas_accumulated_runoff_mm_month` and its active caller.
The active code also now refuses partial river-basin and soil-layer totals when
a required component or entire required column is absent. All eight basin series
are complete over the current 1993–2025 attribution interval, so that safeguard
does not alter its existing totals. `core_integrity_checks.csv` rechecks unit
conversions, all-basin sums, balance/residual signs and four storage endpoints.

[NASA documentation, section 3.5]({NASA}) explicitly specifies the conversion.
All {qa['native_months']} available native files agree with that interpretation. Full-precision extraction
uses the existing basin polygon, cosine-area weights, and identical land support
throughout. Basin area is {qa['area_km2']:.3f} km². Valid native support covers
{100*qa['valid_weight_fraction']:.3f}% of cell-center basin weight
({qa['valid_land_cells']} of {qa['basin_center_cells']} cells). Excluded cells are
not set to zero. Land-average depth times basin area is a proxy scaling convention,
not exact integration over reservoirs or fractional boundary cells. A constant
area factor cancels under fitted affine calibration, but changing spatial support
would not. Maximum native-versus-archived component difference is
{qa['archived_max_component_abs_difference']:.8g} kg/m² per three-hour interval.
This exceeds rounding alone, so exact spatial-preprocessing reproduction of the
old CSV is not claimed. After unit correction, the maximum annual runoff
difference is {qa['native_archived_corrected_annual_max_abs_km3']:.3f} km³/year.
Repeating the fixed GLDAS annual fit on the unit-corrected archived CSV changes
predictions by at most {qa['archive_sensitivity']['max_prediction_difference_km3_year']:.3f}
km³/year and gives a common-period change of
{qa['archive_sensitivity']['archived_corrected_change_2018_2024_vs_2000_2010']:+.3f}.
Thus this small extraction discrepancy does not explain the cross-product result.

The original archive/CSV has only {qa['archived_months']} months. September 2015
and February 2025 are absent. NASA lists both products, but download requests
returned HTTP 401 (authentication required). Nothing was downloaded or filled.
The corrected CSV retains the missing months, and annual 2015 and 2025 remain
unavailable. The comparison therefore excludes 2015 for every model and uses
2018–2024 rather than a partial 2018–2025 mean.

The frozen master and historical outputs retain the old auxiliary field for
reproducibility; do not use that field as monthly runoff. The corrected native
series is `gldas_corrected_monthly.csv` here. Raw observations, original calibration,
manuscript and both previous result folders are unchanged. A coordinated rebuild
is still needed before using the corrected field in old context/correlation/ML
figures or exported datasets. Primary Volga calibration uses ERA5-Land runoff,
not GLDAS, so its -52.3 km³/year epoch contrast is unaffected by this unit fix.
No claim is made that exploratory GLDAS-based diagnostics are unaffected.

## Different-input test

GLDAS and ERA5-Land both use annual OLS with an intercept and the same training
years. No post-2010 values are fitted, no bias offset is added, and no model is
selected here. GLDAS is another land-surface model/forcing product, not gauge
truth or an explicitly routed reservoir model. The original frozen reconstruction
is shown separately because it uses a different, longer training record.
Equal fitted 2000–2010 means are an algebraic consequence of OLS with an
intercept, not independent evidence of agreement. The full-basin mask is also
not an exact Volgograd gauge catchment; calibration does not prove its spatial
pattern or station-to-mouth losses transfer unchanged.

### Historical test: train 2000–2004, predict 2005–2010

Only five training years: this is a weak historical test, explicitly reported.

{table(hist, [('source','Method'), ('rmse_km3_year','RMSE'), ('bias_km3_year','Bias'), ('pearson_r','r')])}

### Published comparison: final fits 2000–2010, nine common years

Test years are 2011–2020 excluding 2015 for **every model**. The original frozen
model's metrics below differ from its earlier ten-year metrics for that reason.

{table(post, [('source','Method'), ('predicted_mean_km3_year','Mean'), ('rmse_km3_year','RMSE'), ('bias_km3_year','Bias'), ('pearson_r','r'), ('centered_rmse_km3_year','Centered RMSE'), ('predicted_observed_std_ratio','SD ratio')])}

Units are km³/year except correlation and SD ratio. Annual observed values are
the unchanged digitization, not original gauge records. The nine-year observed
mean here is {post.observed_mean_km3_year.iloc[0]:.2f}. It must not be compared with
the printed 245.4 or digitized 244.3, which both describe all ten years.
Bias above uses the nine matched digitized years. Exact station
identity/revisions and calendar definition remain unresolved. Neither source
validates the 2021–2025 predictions. No trend-significance claim is made.

### Homogeneous changes on a common available baseline

{table(changes, [('source','Method'), ('recent','Recent period'), ('baseline_km3_year','2000–2010 mean'), ('recent_km3_year','Recent mean'), ('change_km3_year','Change')])}

**This is not the paper's 1993–2002 baseline.** GLDAS starts in 2000, so the full
original contrast cannot be evaluated with these files. No products are spliced.
The complete 2018–2024 comparison excludes 2025, when NASA documents a June 9 switch in
radiation forcing. The same documentation warns that forcing changes may affect
temporal consistency. These caveats prevent treating a different product as an
automatic validation of long-term change. No replacement or causal attribution
is justified simply by a better annual RMSE.

Range flags and clipping are exported in `product_range_flags.csv`. They concern
the fitted predictor range only, not the stability of reservoir operation or
climate-response relationships.

## Longer historical transfer test

Fit all earlier architectures on 1979–1989, then predict 1990–2010 without
refitting. Missing 1991 is excluded everywhere: 20 test years. The recent-15-year
method equals the all-history annual fit here because only 11 training years
exist. This is one stress test, not a new selection criterion.

{table(long_metrics, [('method','Method'), ('rmse_km3_year','1990–2010 RMSE'), ('bias_km3_year','Bias'), ('trend_difference_km3_year_per_year','Trend error')])}

The period change compares 1990–1999 (9 paired observed years) with 2000–2010
(11 years). Predictions and observations use exactly the same years.

{table(long_changes, [('method','Method'), ('observed_change_km3_year','Observed change'), ('predicted_change_km3_year','Predicted change'), ('change_error_km3_year','Change error')])}

A model can improve average RMSE and still get a longer-period change wrong.
Chronological separation prevents numerical leakage but does not establish
physical transferability. [Nicolle et al. (2021)](https://hess.copernicus.org/articles/25/5013/2021/)
explain why temporal transferability needs explicit evaluation. This is not their
RAT procedure and does not test future changes in reservoir management.

## Earlier selection stability

Earlier selected method retained: `{selected}`. Omit one development test block
at a time and rank the unchanged past-only predictions on the remaining blocks:

{table(wins, [('omitted_train_cutoff','Omitted fold training cutoff'), ('method','Lowest remaining RMSE'), ('remaining_pooled_rmse_km3_year','RMSE')])}

All rankings are exported. These are descriptive sensitivity checks, not
selection probabilities or a replacement selection. Both earlier terminal and
post-2010 periods have been inspected, so further iteration cannot make them
fresh independent validation data again.

![Product and historical-change comparison](robustness_comparison.png)

## Source review and remaining limitations

Koronkevich et al. (2023), Figure 1 (p.827) and Table 1 (p.828), were visually
rechecked. The figure is actual regulated Volga flow at Volgograd; the table
prints 245.4 for 2011–2020. Neither provides exact annual numeric gauge records.
The printed mean discrepancy with the original model remains 20.8 km³/year,
independent of annual digitization. Source: https://doi.org/10.31857/S2587556623060092.

The current evidence cannot certify the magnitude of the 2018–2025 change.
Original matched post-2010 observations, especially 2021–2025, remain the most
important missing check. Non-Volga proxy weakness, ERA5/NCEP sea P-E disagreement,
and full attribution uncertainty are unresolved by this Volga-focused review.
This is not a complete recertification of every manuscript calculation.

## Reproduction

Run `review_volga_robustness.py` with the project's `ds` Python environment.
Then run `verify_volga_robustness.py`, which independently aggregates and refits
with Python's standard library, without importing either experiment module.
The protocol is `../../docs/volga_robustness_review/PROTOCOL.md`. Audit records
native-file hashes, preserved files, parameters, and output hashes. Unit tests
cover units, month length/leap years, missingness, chronological fitting and
paired comparisons. Independent standard-library regressions and metrics check
the numerical implementation. Software tests do not remove measurement or
model-structure uncertainty.
"""
    (OUT / "REPORT.md").write_text(body)


def main():
    before = protected_files()
    source_paths = [ROOT / "data/gldas/gldas_volga_monthly.csv",
                    ROOT / "data/era5/volga_era5_land_monthly.csv",
                    *sorted(POLYGON.parent.glob("volgashp.*"))]
    other_hashes = {str(p.relative_to(ROOT)): previous.sha256(p) for p in source_paths}
    monthly = pd.read_csv(ROOT / "output/caspian_master_monthly_dataset.csv", parse_dates=["date"]).set_index("date")
    OUT.mkdir(parents=True, exist_ok=True)
    gldas, native_hashes, qa = extract_gldas()
    annual, fits, metrics, hp, flags, changes, literature = compare_products(monthly, gldas)
    qa["archive_sensitivity"] = archived_extraction_sensitivity(monthly, gldas, annual)
    checks = core_integrity_checks(monthly, qa["area_km2"])
    lm, lp, lf, lc, ranks, selected = historical_checks(monthly)
    for df, name, idx in [(gldas, "gldas_corrected_monthly.csv", True),
                          (annual, "product_annual_predictions.csv", True),
                          (metrics, "product_metrics.csv", False), (hp, "product_historical_predictions.csv", False),
                          (flags, "product_range_flags.csv", False), (changes, "product_epoch_changes.csv", False),
                          (lm, "long_horizon_metrics.csv", False), (lp, "long_horizon_predictions.csv", False),
                          (lc, "long_horizon_changes.csv", False), (ranks, "selection_stability.csv", False),
                          (checks, "core_integrity_checks.csv", False)]:
        write_csv(df, name, idx)
    (OUT / "parameters.json").write_text(json.dumps({"matched_products": fits, "long_horizon": lf}, indent=2)+"\n")
    figure(annual, literature, changes, lc)
    report(qa, metrics, changes, lm, lc, ranks, selected, flags)
    after = protected_files()
    if before != after:
        raise AssertionError("Protected files changed")
    for name, digest in native_hashes.items():
        if previous.sha256(ROOT / name) != digest:
            raise AssertionError(f"Native file changed: {name}")
    if other_hashes != {str(p.relative_to(ROOT)): previous.sha256(p) for p in source_paths}:
        raise AssertionError("Auxiliary inputs changed")
    audit = {"protected_files_unchanged": True, "protected_sha256": after,
             "native_sha256": native_hashes, "gldas_extraction": qa,
             "other_input_sha256": other_hashes,
             "protocol_sha256": previous.sha256(DOCS / "PROTOCOL.md"),
             "script_sha256": previous.sha256(Path(__file__)),
             "pipeline_sha256": previous.sha256(ROOT / "build_caspian_optimized_pipeline.py"),
             "post2010_used_for_fit_or_selection": False, "new_method_selected": False,
             "negative_product_slopes": [m for m in fits if m["slope"] < 0],
             "final_product_clipped_values": int(flags.clipped.sum()),
             "retrospective_not_blinded": True,
             "output_sha256": {p.name: previous.sha256(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "audit.json"}}
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print("Extraction QA:", qa)
    print(metrics[["source", "evaluation", "rmse_km3_year", "bias_km3_year", "pearson_r"]].to_string(index=False))
    print(changes.to_string(index=False))
    print(lc.to_string(index=False))
    print("Protected files unchanged; no new winner selected.")


if __name__ == "__main__":
    main()

"""Independent, non-mutating audit of the shelf/phase diagnostic.

All outputs go into a new folder. This does not choose or implement a v7 budget.
Pixel volumes, cell-area elevation histograms and calendar boundary estimates
are recomputed without importing the diagnostic being checked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from docs.budget_revision.relabel_v6_figures import BASELINE, check_manifest

PERIODS = {"1993-2002": (1993, 2002), "2003-2010": (2003, 2010),
           "2011-2017": (2011, 2017), "2018-2024": (2018, 2024)}
DATES = pd.date_range("1993-01-01", "2024-12-01", freq="MS")
MASTER = ROOT / "output/era5_land_correction_20261025/input_correction_only/caspian_master_monthly_dataset.csv"
DIAGNOSTIC = ROOT / "output/pe_shelf_phase_diagnostic_20261107"
SOURCES = [Path(__file__), MASTER, ROOT / "data/dahiti/dahiti.csv",
           ROOT / "data/bathymetry/gebco_caspian_2026.nc",
           ROOT / "data/CaspianSea.gpkg",
           ROOT / "data/era5-caspian-sea/data_stream-moda_stepType-avgad.nc",
           ROOT / "docs/budget_revision/pe_shelf_phase_diagnostic.py",
           ROOT / "docs/manuscript_v6/build_manuscript_v6.py",
           ROOT / "docs/manuscript_v6/DoesCaspian_v6_draft.pdf",
           *sorted(DIAGNOSTIC.glob("*"))]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_monthly(path):
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    return frame


def epoch_values(series):
    series = series.reindex(DATES)
    assert series.notna().all()
    annual = series.groupby(series.index.year).sum()
    out = {name: float(annual.loc[a:z].mean()) for name, (a, z) in PERIODS.items()}
    out["change"] = out["2018-2024"] - out["1993-2002"]
    return out


def welch_se(series):
    """Sampling SE only, not uncertainty of boundary interpolation or flux bias."""
    series = series.reindex(DATES)
    assert series.notna().all()
    annual = series.groupby(series.index.year).sum()
    return float(np.sqrt(annual.loc[1993:2002].var(ddof=1) / 10
                         + annual.loc[2018:2024].var(ddof=1) / 7))


def pixels():
    with xr.open_dataset(ROOT / "data/bathymetry/gebco_caspian_2026.nc") as ds:
        lat, lon = ds.lat.values, ds.lon.values
        z = ds.elevation.values.astype(float)
    poly = gpd.read_file(ROOT / "data/CaspianSea.gpkg").to_crs(4326).geometry.union_all()
    xx, yy = np.meshgrid(lon, lat)
    mask = shapely.contains_xy(poly, xx, yy) & np.isfinite(z)
    # Same physical pixel-area convention as v6, independent accumulation.
    area = (6371.0088 ** 2 * np.deg2rad(np.abs(np.diff(lat)).mean())
            * np.deg2rad(np.abs(np.diff(lon)).mean()) * np.cos(np.deg2rad(yy)))
    return z[mask], area[mask], xx[mask], yy[mask]


def exact_volume_function(z, area):
    order = np.argsort(z)
    z = z[order]
    ca = np.r_[0.0, np.cumsum(area[order])]
    caz = np.r_[0.0, np.cumsum(area[order] * z)]

    def volume(h):
        values = np.asarray(h, dtype=float)
        n = np.searchsorted(z, values, side="right")
        return (values * ca[n] - caz[n]) / 1000
    return volume


def spatial(master, z, area, x, y):
    with xr.open_dataset(ROOT / "data/era5-caspian-sea/data_stream-moda_stepType-avgad.nc") as ds:
        lat, lon = ds.latitude.values, ds.longitude.values
        dates = pd.DatetimeIndex(ds.valid_time.values).to_period("M").to_timestamp()
        # Float64 arithmetic independent of the diagnostic's float32 tp+e sum.
        flux = ds.tp.values.astype(float) + ds.e.values.astype(float)
    assert np.allclose(np.diff(lat), -.25) and np.allclose(np.diff(lon), .25)
    cell_x = np.searchsorted(lon + .125, x, side="right")
    cell_y = np.searchsorted(-lat + .125, -y, side="right")
    outside = (cell_x >= len(lon)) | (cell_y >= len(lat)) | (x < lon[0] - .125) | (y > lat[0] + .125)
    assert area[outside].sum() < 1.0
    cell_x = np.clip(cell_x, 0, len(lon) - 1)
    cell_y = np.clip(cell_y, 0, len(lat) - 1)
    cell = cell_y * len(lon) + cell_x
    elevations, group = np.unique(z, return_inverse=True)
    ncell, nz = len(lat) * len(lon), len(elevations)
    hist = np.bincount(cell * nz + group, weights=area, minlength=ncell * nz).reshape(ncell, nz)
    cumulative = np.c_[np.zeros(ncell), np.cumsum(hist, axis=1)]
    h = master.caspian_level_m.reindex(DATES)
    wet = cumulative[:, np.searchsorted(elevations, h, side="right")].T
    raw = pd.DataFrame(flux.reshape(len(dates), ncell), index=dates).reindex(DATES).to_numpy()
    assert np.isfinite(raw).all()
    monthly_depth_m = raw * DATES.days_in_month.to_numpy()[:, None]
    values = np.sum(monthly_depth_m * wet, axis=1) / 1000
    ref_area = cumulative[:, np.searchsorted(elevations, h.median(), side="right")]
    fixed = np.sum(monthly_depth_m * ref_area, axis=1) / 1000
    expected = read_monthly(DIAGNOSTIC / "pe_monthly.csv")
    error = float(np.max(np.abs(values - expected.cell_resolved_km3)))
    area_error = float(np.max(np.abs(wet.sum(axis=1) - master.caspian_area_km2.reindex(DATES))))
    assert error < 1e-5 and area_error < .01
    return pd.DataFrame({"cell_wet_area": values, "fixed_wet_reference_area": fixed}, index=DATES), {
        "max_flux_difference_from_claude_km3_month": error,
        "max_area_difference_from_v6_km2": area_error,
        "pixels_outside_era5_extent_km2": float(area[outside].sum()),
    }


def storage(master, volume):
    h = master.caspian_level_m.loc["1992-12":"2025-01"]
    assert h.notna().all() and len(h) == 386
    raw = pd.read_csv(ROOT / "data/dahiti/dahiti.csv", parse_dates=["datetime"]).set_index("datetime").sort_index()
    assert raw.index.is_unique and raw.wse.notna().all()
    raw_mean = raw.wse.resample("MS").mean()
    mean_error = float((raw_mean.reindex(h.index) - h).abs().max())
    assert mean_error < 1e-6  # prepared master rounds metres to six decimals
    boundaries = pd.date_range("1993-01-01", "2025-01-01", freq="MS")
    midpoints = h.index + (h.index + pd.offsets.MonthBegin(1) - h.index) / 2
    next_h = h.shift(-1)
    half = ((h + next_h) / 2).iloc[:-1]
    boundary_h = pd.DataFrame(index=boundaries)
    boundary_h["adjacent_month_mean_level"] = half.values
    boundary_h["calendar_midpoint_linear"] = np.interp(boundaries.asi8, midpoints.asi8, h)
    mean_times = raw.index.to_series().resample("MS").mean().reindex(h.index)
    missing_times = mean_times.isna()
    assert list(mean_times.index[missing_times]) == [pd.Timestamp("2021-01-01")]
    # v6's single interpolated level has no observation centroid; retain the
    # calendar midpoint for this explicitly identified missing month.
    mean_times.loc[missing_times] = midpoints[missing_times]
    assert mean_times.notna().all() and mean_times.is_monotonic_increasing
    boundary_h["mean_observation_time_linear"] = np.interp(boundaries.asi8, pd.DatetimeIndex(mean_times).asi8, h)
    boundary_h["raw_observations_linear"] = np.interp(boundaries.asi8, raw.index.asi8, raw.wse)
    right = np.searchsorted(raw.index.asi8, boundaries.asi8, side="left")
    assert (right > 0).all() and (right < len(raw)).all()
    left = right - 1
    brackets = pd.DataFrame({"left_date": raw.index[left], "right_date": raw.index[right],
                             "left_level_m": raw.wse.iloc[left].values,
                             "right_level_m": raw.wse.iloc[right].values}, index=boundaries)
    brackets["gap_days"] = (brackets.right_date - brackets.left_date).dt.total_seconds() / 86400
    monthly = pd.DataFrame(index=DATES)
    monthly["v6"] = master.caspian_storage_change_km3.reindex(DATES)
    for col in boundary_h:
        monthly[col] = np.diff(volume(boundary_h[col]))
    monthly["adjacent_month_mean_volume"] = np.diff((volume(h.iloc[:-1]) + volume(h.iloc[1:])) / 2)
    expected = read_monthly(DIAGNOSTIC / "storage_phase_monthly.csv")
    error = float((monthly.adjacent_month_mean_level - expected.end_of_month_km3).abs().max())
    assert error < .01
    detail = {}
    for label, (a, b) in PERIODS.items():
        detail[label] = {}
        for col in boundary_h:
            ends = boundary_h[col].loc[[f"{a}-01-01", f"{b+1}-01-01"]]
            rate = float(np.diff(volume(ends))[0] / (b - a + 1))
            assert abs(rate - epoch_values(monthly[col])[label]) < 1e-10
            detail[label][col] = {"start_m": float(ends.iloc[0]), "end_m": float(ends.iloc[-1]), "rate_km3_year": rate}
    return monthly, boundary_h, brackets, {
        "monthly_mean_vs_prepared_max_m": mean_error,
        "exact_pixel_vs_claude_curve_max_km3_month": error,
        "raw_interpolation_max_bracket_days": float(brackets.gap_days.max()),
        "observation_centroid_missing_months": [str(x.date()) for x in mean_times.index[missing_times]],
        "mean_sample_date_minus_calendar_midpoint_days_minmax": [
            float(((pd.DatetimeIndex(mean_times) - midpoints).total_seconds() / 86400).min()),
            float(((pd.DatetimeIndex(mean_times) - midpoints).total_seconds() / 86400).max())],
        "endpoint_checks": detail,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(out)
    protected = check_manifest(BASELINE)
    before = {str(p.relative_to(ROOT)): sha(p) for p in SOURCES}
    master = read_monthly(MASTER)
    z, area, x, y = pixels()
    volume = exact_volume_function(z, area)
    pe, pe_checks = spatial(master, z, area, x, y)
    state, boundary_h, brackets, phase_checks = storage(master, volume)
    budget = read_monthly(BASELINE / "budget_monthly.csv")
    pe_primary = master.pe_sea_cm.reindex(DATES) * master.caspian_area_km2.reindex(DATES) * 1e-5
    # Preserve the frozen river terms; do not back-solve inflow from closure.
    rivers = budget.river_km3_month.reindex(DATES)
    results = {"storage_" + col: epoch_values(state[col]) for col in state}
    results.update({"pe_" + col: epoch_values(pe[col]) for col in pe})
    for col in state:
        results["residual_" + col] = epoch_values(state[col] - pe_primary - rivers)
    results["residual_joint_adjacent_mean_and_cell_pe"] = epoch_values(state.adjacent_month_mean_level - pe.cell_wet_area - rivers)
    results["pe_v6"] = epoch_values(pe_primary)
    sampling = {col: {"storage_welch_se_km3_year": welch_se(state[col]),
                      "residual_welch_se_km3_year": welch_se(state[col] - pe_primary - rivers)}
                for col in state}
    out.mkdir(parents=True)
    payloads = {"period_results.json": results, "checks.json": {"spatial": pe_checks, "storage": phase_checks},
                "sampling_se.json": sampling,
                "interpretation.json": {
                    "no_new_main_budget_selected": True,
                    "raw_interpolation_is_sensitivity_not_ground_truth": True,
                    "monthly_means_are_not_exact_midpoint_states": True,
                    "raw_interpolation_preserves_the_january_2021_long_gap_flag": True,
                    "calendar_alignment_does_not_remove_boundary_estimation_error": True,
                    "sampling_se_does_not_bound_systematic_timing_error": True,
                    "new_cases_are_outside_frozen_30240_scenarios": True,
                    "static_era5_land_sea_mask_error_is_not_bounded_by_spatial_test": True,
                },
                "monthly_storage.json": json.loads(state.to_json(orient="table", date_format="iso")),
                "boundary_levels.json": json.loads(boundary_h.to_json(orient="table", date_format="iso")),
                "raw_boundary_brackets.json": json.loads(brackets.to_json(orient="table", date_format="iso"))}
    for name, payload in payloads.items():
        (out / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    assert before == {str(p.relative_to(ROOT)): sha(p) for p in SOURCES}
    check_manifest(BASELINE)
    audit = {"input_sha256": before,
             "protected_v6_inputs": len(protected["input_sha256"]),
             "protected_v6_outputs": len(protected["output_sha256"]),
             "v6_and_manuscript_unchanged": True,
             "output_sha256": {p.name: sha(p) for p in sorted(out.iterdir())}}
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k: v["change"] for k, v in results.items()}, indent=2))
    print(out)


if __name__ == "__main__":
    main()

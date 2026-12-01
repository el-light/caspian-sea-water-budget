"""Read-only independent audit of v7, with results in a new directory.

No imports from rebuild_v7 or verify_v7. Storage, including the smoothed case,
is rebuilt from GEBCO pixels. This audit never updates frozen manifests.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from docs.budget_revision.audit_pe_shelf_phase import pixels, exact_volume_function
from docs.budget_revision.relabel_v6_figures import check_manifest

V6 = ROOT / "output/budget_revision_20261105_v6"
V7 = ROOT / "output/budget_revision_20261107_v7"
PERIODS = {"1993-2002": (1993, 2002), "2003-2010": (2003, 2010),
           "2011-2017": (2011, 2017), "2018-2024": (2018, 2024)}
DELTA = "2018-2024 minus 1993-2002"
DATES = pd.date_range("1993-01-01", "2024-12-01", freq="MS")
BOUNDARIES = pd.date_range("1993-01-01", "2025-01-01", freq="MS")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return pd.read_csv(path, index_col=0, parse_dates=True)


def period(s):
    values = {name: float(s.loc[str(a):str(z)].sum() / (z - a + 1))
              for name, (a, z) in PERIODS.items()}
    values[DELTA] = values["2018-2024"] - values["1993-2002"]
    return pd.Series(values)


def scenario_range(frame, storage):
    st = np.array([storage[r.storage_case][r.period] for r in frame.itertuples()])
    residual = st - frame.sea_pe.to_numpy() - frame.river.to_numpy()
    return st, residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    check_manifest(V6)
    manifest = json.loads((V7 / "audit.json").read_text())
    provenance_mismatches = []
    for key, base in [("input_sha256", ROOT), ("output_sha256", V7)]:
        for name, expected in manifest[key].items():
            actual = sha(base / name)
            if expected != actual:
                provenance_mismatches.append({"kind": key, "file": name,
                                               "recorded": expected, "current": actual})
    protected = {ROOT / p for p in manifest["input_sha256"]}
    protected.update(p for folder in [V7, ROOT / "docs/manuscript_v7", ROOT / "to_prof/2026-11-08_water_budget_v7"]
                     for p in folder.rglob("*") if p.is_file() and "__pycache__" not in str(p))
    protected.update([Path(__file__), ROOT / "docs/budget_revision/audit_pe_shelf_phase.py",
                      ROOT / "data/bathymetry/gebco_caspian_2026.nc", ROOT / "data/CaspianSea.gpkg"])
    before = {str(p.relative_to(ROOT)): sha(p) for p in sorted(protected)}
    z, area, _, _ = pixels()
    volume = exact_volume_function(z, area)
    order = np.argsort(z)
    zs = z[order]
    cumulative_area = np.r_[0., np.cumsum(area[order])]
    wet_area = lambda level: cumulative_area[np.searchsorted(zs, level, side="right")]

    # Derive the documented smoothed curve from pixel areas, not v7's saved
    # smoothed storage (the supplied verify_v7.py reads that case from v7).
    native_grid = np.arange(-35., -19.95, .05)
    # The legacy curve evaluates the native float grid, then writes six-decimal
    # level labels. Reproduce that explicit quantization before band grouping.
    grid = np.round(native_grid, 6)
    heights = np.unique(np.floor(grid).astype(int))
    raw_area = wet_area(native_grid)
    band_area = np.array([raw_area[np.floor(grid).astype(int) == h].mean() for h in heights])
    interpolated_area = np.interp(grid, heights + .5, band_area)
    integrated = np.r_[0., np.cumsum((interpolated_area[1:] + interpolated_area[:-1]) / 2 * np.diff(grid) / 1000)]
    smooth_volume = lambda level: np.interp(level, grid, integrated)

    h = read(V6 / "sea_level_volume_through_202602.csv").caspian_level_m.loc["1992-12":"2025-01"]
    raw = pd.read_csv(ROOT / "data/dahiti/dahiti.csv", parse_dates=["datetime"]).set_index("datetime").wse.sort_index()
    observed_means = raw.resample("MS").mean().reindex(h.index)
    assert list(observed_means.index[observed_means.isna()]) == [pd.Timestamp("2021-01-01")]
    assert (observed_means - h).abs().max() < 1e-6
    edge = ((h.shift(1) + h) / 2).reindex(BOUNDARIES)
    assert edge.notna().all()
    changes, raw_changes = {}, {}
    raw_edge = np.interp(BOUNDARIES.asi8, raw.index.asi8, raw.values)
    offsets = {"primary": 0., "datum_-1.0m": -1., "datum_-0.5m": -.5,
               "datum_+0.5m": .5, "datum_+1.0m": 1.}
    for name, offset in offsets.items():
        changes[name] = pd.Series(np.diff(volume(edge + offset)), index=DATES)
        raw_changes[name] = pd.Series(np.diff(volume(raw_edge + offset)), index=DATES)
    changes["smoothed_hypsometry"] = pd.Series(np.diff(smooth_volume(edge)), index=DATES)
    raw_changes["smoothed_hypsometry"] = pd.Series(np.diff(smooth_volume(raw_edge)), index=DATES)
    storage = {name: period(values) for name, values in changes.items()}

    g = read(ROOT / "output/methodology/altimetry_dahiti_vs_grealm_monthly.csv")
    alignment = (g.dahiti_cm - g.grealm_cm).loc["1993":"2002"].mean()
    levels = (g.grealm_cm + alignment) / 100
    g_edge = (levels.shift(1) + levels) / 2
    g_period = {}
    for name, (a, b) in PERIODS.items():
        ends = g_edge.reindex(pd.to_datetime([f"{a}-01-01", f"{b+1}-01-01"]))
        assert ends.notna().all()
        g_period[name] = float(np.diff(volume(ends))[0] / (b-a+1))
    g_period[DELTA] = g_period["2018-2024"] - g_period["1993-2002"]
    storage["grealm_endpoint_comparison"] = pd.Series(g_period)

    six, seven = read(V6 / "budget_monthly.csv"), read(V7 / "budget_monthly.csv")
    unchanged = ["sea_pe_km3_month", "volga_km3_month", "nonvolga_km3_month", "river_km3_month"]
    assert six[unchanged].equals(seven[unchanged])
    np.testing.assert_allclose(changes["primary"], seven.storage_km3_month, rtol=0, atol=2e-6)
    independent = seven.copy()
    independent.storage_km3_month = changes["primary"]
    independent.residual_km3_month = independent.storage_km3_month - independent.sea_pe_km3_month - independent.river_km3_month
    table = independent.apply(period)
    published = pd.concat([pd.read_csv(V7 / "table1_period_budget.csv", index_col=0),
                           pd.read_csv(V7 / "period_changes.csv", index_col=0)])
    error = float(np.max(np.abs(table.to_numpy() - published.to_numpy())))
    assert error < 5e-6

    scenarios = pd.read_csv(V7 / "coherent_budget_scenarios.csv")
    st, residual = scenario_range(scenarios, storage)
    scenario_error = float(np.max(np.abs(residual - scenarios.residual.to_numpy())))
    mask = scenarios.period.eq(DELTA).to_numpy()
    bounds = [float(residual[mask].min()), float(residual[mask].max())]
    storage_error = {name: float(np.max(np.abs(scenarios.loc[scenarios.storage_case.eq(name), "storage"]
                         - scenarios.loc[scenarios.storage_case.eq(name), "period"].map(values))))
                     for name, values in storage.items()}
    assert scenario_error < 5e-6, {"scenario_error": scenario_error, "by_case": storage_error}
    assert max(storage_error.values()) < 5e-6, storage_error

    # Cross the raw-boundary method with the six DAHITI volume/area cases only.
    # G-REALM has no corresponding raw-series estimator in this audit.
    raw_storage = {name: period(s) for name, s in raw_changes.items()}
    crossed = scenarios.loc[mask & ~scenarios.storage_case.eq("grealm_endpoint_comparison")].copy()
    _, raw_residual = scenario_range(crossed, raw_storage)
    raw_witness = crossed.iloc[int(np.argmin(raw_residual))].to_dict()
    raw_witness["audited_raw_storage"] = float(raw_storage[raw_witness["storage_case"]][DELTA])
    raw_witness["audited_raw_residual"] = float(raw_residual.min())

    annual = independent.groupby(independent.index.year).sum().rename(columns=lambda c: c.replace("_km3_month", ""))
    annual["volga_minus_sea_pe"] = annual.volga - annual.sea_pe
    se_table = pd.read_csv(V7 / "table2b_interannual_sampling.csv").set_index("component")
    se_errors = {}
    for name in annual:
        groups = [annual[name].loc[1993:2002], annual[name].loc[2018:2024]]
        for lag, col in [(0, "welch_se_km3_year"), (1, "hac1_se_km3_year"), (2, "hac2_se_km3_year")]:
            estimates = [sm.OLS(group.to_numpy(), np.ones((len(group), 1))).fit() for group in groups]
            se = float(np.sqrt(sum(cov_hac(model, nlags=lag, use_correction=True)[0, 0] for model in estimates)))
            se_errors[name + "_" + col] = abs(se - se_table.loc[name, col])
    assert max(se_errors.values()) < 5e-6
    sem = read(ROOT / "output/methodology/altimetry_dahiti_monthly_sem.csv").sem_cm
    weights = {pd.Timestamp("1993-01-01"): 1/10, pd.Timestamp("2003-01-01"): -1/10,
               pd.Timestamp("2018-01-01"): -1/7, pd.Timestamp("2025-01-01"): 1/7}
    sigma2 = 0.
    for date, weight in weights.items():
        sig = sem.reindex([date-pd.offsets.MonthBegin(1), date]).to_numpy()
        assert np.isfinite(sig).all()
        sigma2 += weight**2 * .25 * (sig**2).sum() * (wet_area(edge[date]) / 1e5)**2
    endpoint_sd = float(np.sqrt(sigma2))
    uncertainty = pd.read_csv(V7 / "table2_uncertainty_components.csv").set_index("component")
    endpoint_difference = endpoint_sd - uncertainty.loc["Storage", "conditional_standard_deviation_km3_year"]
    assert abs(endpoint_difference) < 1e-5

    windows = pd.read_csv(V7 / "secondary/window_sensitivity.csv")
    for row in windows.itertuples():
        a, b = int(row.baseline[:4]), int(row.recent[:4])
        for name in ["storage", "residual"]:
            result = annual[name].loc[b:2024].mean() - annual[name].loc[a:2002].mean()
            assert abs(result - getattr(row, name)) < 5e-6

    findings = {"table1_max_error_km3_year": error, "all_scenario_max_error_km3_year": scenario_error,
                "storage_case_max_errors": storage_error, "selected_residual_range": bounds,
                "statistical_se_max_error": max(se_errors.values()), "endpoint_sd_exact_area": endpoint_sd,
                "endpoint_sd_difference": endpoint_difference, "river_and_pe_monthly_exactly_equal_v6": True,
                "windows_verified": len(windows), "v7_manifest_mismatches": provenance_mismatches,
                "raw_boundary_crossed_dahti_only": {"count": len(crossed),
                    "range": [float(raw_residual.min()), float(raw_residual.max())], "minimum_witness": raw_witness,
                    "separate_audit_not_added_to_v7": True}}
    out.mkdir(parents=True)
    (out / "checks.json").write_text(json.dumps(findings, indent=2, allow_nan=False) + "\n")
    assert before == {str(p.relative_to(ROOT)): sha(p) for p in sorted(protected)}
    check_manifest(V6)
    (out / "audit.json").write_text(json.dumps({"date": "2026-11-08", "source_sha256": before,
            "original_files_unchanged": True, "output_sha256": {"checks.json": sha(out / "checks.json")}}, indent=2) + "\n")
    print(json.dumps(findings, indent=2))


if __name__ == "__main__":
    main()

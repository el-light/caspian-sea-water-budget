"""Versioned 3 November budget revision. No downloads or in-place pipeline writes.

Run: python -B docs/budget_revision/rebuild.py --out output/budget_revision_20261104_v4
Use --preview-only for the mandatory pre-repair controls (writes no files).
See PROTOCOL.md for scientific assumptions and remaining limitations.
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CORRECTED = ROOT / "output/era5_land_correction_20261025/input_correction_only"
MASTER = CORRECTED / "caspian_master_monthly_dataset.csv"
GAUGES = ROOT / "output/source_layers/grdc_caspian_target_stations_monthly.csv"
ZIP = ROOT / "prof_sent/ALL_DIGITIZED_CASPIAN_VOLGA_SERIES_CSV_PACKAGE.zip"
PERIODS = {"1993-2002": (1993, 2002), "2003-2010": (2003, 2010),
           "2011-2017": (2011, 2017), "2018-2024": (2018, 2024)}
DELTA = "2018-2024 minus 1993-2002"
DATES = pd.date_range("1993-01-01", "2024-12-01", freq="MS", name="date")
NONVOLGA = ("kura_aras", "ural", "terek", "sulak", "sefirdroor", "atrek", "emba")
CORE = ["storage", "sea_pe", "volga", "nonvolga", "river", "residual"]
SHARE_COLUMNS = CORE + ["volga_reconstruction", "volga_monthly_model_allocated"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read_monthly(path):
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    idx = frame.index
    if idx.has_duplicates or not idx.is_monotonic_increasing or not idx.equals(idx.to_period("M").to_timestamp()):
        raise ValueError(f"Invalid monthly calendar: {path}")
    return frame


def annual(s):
    """Complete calendar years only; duplicate or non-month-start rows are errors."""
    if s.index.has_duplicates or not s.index.equals(s.index.to_period("M").to_timestamp()):
        raise ValueError("Invalid monthly calendar")
    g = s.groupby(s.index.year)
    return g.sum(min_count=12).where(g.count().eq(12))


def period_values(s):
    result = {}
    for label, (a, b) in PERIODS.items():
        x = s.reindex(pd.date_range(f"{a}-01-01", f"{b}-12-01", freq="MS"))
        if x.isna().any():
            raise ValueError(f"Incomplete {label}: {s.name}")
        result[label] = float(x.sum() / (b - a + 1))
    result[DELTA] = result["2018-2024"] - result["1993-2002"]
    return pd.Series(result)


def allocate_annual(totals, shape):
    """Mass-conserving modeled monthly allocation; never a monthly observation."""
    if totals.index.has_duplicates or totals.isna().any() or (totals < 0).any():
        raise ValueError("Invalid annual totals")
    out = []
    for year, total in totals.items():
        ix = pd.date_range(f"{int(year)}-01-01", f"{int(year)}-12-01", freq="MS")
        x = shape.reindex(ix)
        if x.isna().any() or (x < 0).any() or x.sum() <= 0:
            raise ValueError(f"Invalid monthly allocation weights in {year}")
        out.append(x / x.sum() * total)
    result = pd.concat(out).sort_index()
    np.testing.assert_allclose(annual(result).reindex(totals.index), totals, atol=1e-10, rtol=0)
    return result


def fit(x, y, minimum=24):
    j = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna().sort_index()
    if len(j) < minimum or j.x.std() <= 0:
        raise ValueError("Insufficient regression support")
    slope, intercept = np.polyfit(j.x, j.y, 1)
    pred = (slope * x + intercept).clip(lower=0)
    errors = pred.reindex(j.index) - j.y
    meta = {"n_months": len(j), "first_month": str(j.index[0].date()),
            "last_month": str(j.index[-1].date()), "slope": float(slope), "intercept": float(intercept),
            "training_rmse_km3_month": float(np.sqrt(np.mean(errors**2))),
            "training_bias_km3_month": float(errors.mean()), "clipped_months": int((slope*x+intercept < 0).sum())}
    return pred, meta, j


def references(master):
    with zipfile.ZipFile(ZIP) as z:
        long = pd.read_csv(z.open("Master_Annual_Long.csv"))
    if long.duplicated(["Year", "Series_ID"]).any():
        raise ValueError("Duplicate professor-package observations")
    w = long.pivot(index="Year", columns="Series_ID", values="Value")
    c = pd.concat([w.VOLGA_Q_HR.loc[1993:2021], w.GKS25_Q.loc[2022:2024]])
    p = pd.Series({y: q * (366 if calendar.isleap(int(y)) else 365) * 86400 / 1e9
                  for y, q in w.POPOV_Q.loc[1993:2024].items()})
    alt = c.copy()
    alt.loc[2024] = 232.1
    rec = master.inflow_volga_km3_calibrated_proxy
    annuals = {"composite": c, "popov_pavlova": p, "composite_2024_dam": alt,
               "reconstruction_check": annual(rec).loc[1993:2024]}
    if any(not s.index.equals(pd.Index(range(1993, 2025))) or s.isna().any() for s in annuals.values()):
        raise ValueError("Incomplete 1993-2024 reference")
    monthly = {k: allocate_annual(s, rec).reindex(DATES) for k, s in annuals.items()}
    saved = pd.read_csv(ROOT / "output/volga_post2010_validation/figure5_20261025/volga_annual_1993_2025.csv", index_col=0)
    np.testing.assert_allclose(c, saved.published_composite_km3.reindex(c.index), atol=0.00051, rtol=0)
    return annuals, monthly, w


def assemble(master, volga, nonvolga):
    f = pd.DataFrame(index=DATES)
    f["storage"] = master.caspian_storage_change_km3.reindex(DATES)
    f["sea_pe"] = master.pe_sea_km3.reindex(DATES)
    f["volga"] = volga.reindex(DATES)
    f["nonvolga"] = nonvolga.reindex(DATES)
    f["river"] = f.volga + f.nonvolga
    f["residual"] = f.storage - f.sea_pe - f.river
    if f.isna().any().any():
        raise ValueError("Incomplete revised budget")
    np.testing.assert_allclose(f.storage, f.sea_pe + f.river + f.residual, atol=1e-10, rtol=0)
    return f


def controls(master, vm):
    before = assemble(master, vm["composite"], master.estimated_nonvolga_inflow_km3)
    v, r = period_values(before.volga)[DELTA], period_values(before.residual)[DELTA]
    np.testing.assert_allclose([v, r], [-37.1985714285714, 27.487777288604462], atol=2e-5, rtol=0)
    return before, {"volga_change_km3_year": v, "residual_change_km3_year": r, "passed": True}


def complete_tributaries(a, b, ratio):
    if np.isscalar(ratio):
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("Invalid tributary ratio")
    else:
        ratio = ratio.reindex(a.index)
        if ratio.isna().any() or (ratio <= 0).any():
            raise ValueError("Incomplete seasonal tributary ratios")
    return a.fillna(b / ratio) + b.fillna(a * ratio)


def year_cluster_fit(j, prediction_x, rng):
    """Resample intact year clusters; no fabricated month adjacency."""
    years = np.unique(j.index.year)
    chosen = rng.choice(years, len(years), replace=True)
    sampled = pd.concat([j.loc[j.index.year == y] for y in chosen])
    slope, intercept = np.polyfit(sampled.x, sampled.y, 1)
    return (slope * prediction_x + intercept).clip(lower=0)


def verify_native_gauges(gauges):
    """Verify the added pre-1979 overlap against native GRDC, without exporting it."""
    import xarray as xr
    source = ROOT/"data/discharge/grdc_caspian_rivers_monthly/grdc_large_region_monthly.nc"
    errors = {}
    with xr.open_dataset(source) as ds:
        for station,key in [(2421400,"sefirdrud_shahrud_looshan"),(2421450,"sefirdrud_qezel_owzan_gilvan"),
                            (2319200,"ural_kushum"),(2919100,"ural_orenburg")]:
            q = ds.sel(id=station).runoff_mean.to_series().replace(-999.,np.nan)
            q.index = q.index.to_period("M").to_timestamp()
            volume = (q*q.index.days_in_month*86400/1e9).reindex(gauges.index)
            prepared = gauges[f"grdc_{key}_km3_month"]
            if not volume.isna().equals(prepared.isna()):
                raise ValueError(f"Native station missingness mismatch: {key}")
            error = float((volume-prepared).abs().max())
            if error > 1e-6: raise ValueError(f"Native station conversion mismatch: {key}")
            errors[key] = error
    return errors


def sefidrud_extension(target, prediction, adjustment_end="2015-12-01"):
    """Completed tributary target first; a documented model extension thereafter.

    The target itself is partly estimated, not a downstream observed discharge.
    The scale factor is fitted on matched historic months only. The final partial
    year is never silently treated as a full calendar year.
    """
    target = target.reindex(prediction.index)
    if target.dropna().lt(0).any() or prediction.dropna().lt(0).any():
        raise ValueError("Negative Sefidrud target or prediction")
    factor = 1.0
    count = 0
    if adjustment_end is not None:
        dates = pd.date_range("2011-01-01", adjustment_end, freq="MS")
        paired = pd.DataFrame({"target": target, "prediction": prediction}).reindex(dates)
        if paired.isna().any().any() or paired.prediction.sum() <= 0:
            raise ValueError("Incomplete or nonpositive Sefidrud adjustment support")
        factor = float(paired.target.sum() / paired.prediction.sum())
        count = len(paired)
    result = target.combine_first(prediction * factor)
    return result, {"adjustment_factor": factor, "adjustment_start": "2011-01-01" if count else None,
                    "adjustment_end": adjustment_end, "adjustment_months": count,
                    "target_last_month": str(target.last_valid_index().date())}


def repairs(master, gauges, n_boot=1000):
    meta, diagnostics = [], []
    x = master.runoff_ural_with_region_km3_proxy
    primary_u, u_meta, u_j = fit(x, master.grdc_ural_kushum_km3_month)
    meta.append({"model": "ural_kushum_only", **u_meta})
    pairs = gauges[["grdc_ural_orenburg_m3s", "grdc_ural_kushum_m3s"]].dropna()
    years = sorted(set(pairs.index.year))
    cut = years[int(len(years) * .8)]
    train, test = pairs.loc[pairs.index.year < cut], pairs.loc[pairs.index.year >= cut]
    b, a = np.polyfit(train.iloc[:, 0], train.iloc[:, 1], 1)
    e = np.clip(a + b * test.iloc[:, 0], 0, None) - test.iloc[:, 1]
    diagnostics.append({"model": "ural_station_transfer", "test_start_year": cut,
                        "n_test_months": len(test), "rmse_m3s": float(np.sqrt(np.mean(e**2))),
                        "bias_m3s": float(e.mean()), "r": float(test.corr().iloc[0, 1]),
                        "scope": "chronological station-transfer test, not a mouth-flow validation"})
    b, a = np.polyfit(pairs.iloc[:, 0], pairs.iloc[:, 1], 1)
    transferred = (a + b * master.grdc_ural_orenburg_m3s).clip(lower=0) * master.index.days_in_month * 86400 / 1e9
    u_target = master.grdc_ural_kushum_km3_month.fillna(transferred)
    alt_u, alt_meta, _ = fit(x, u_target)
    meta.append({"model": "ural_kushum_or_transferred_orenburg", **alt_meta})
    ural = {"kushum_only": primary_u, "transferred_orenburg": alt_u}

    ca = "grdc_sefirdrud_shahrud_looshan_km3_month"
    cb = "grdc_sefirdrud_qezel_owzan_gilvan_km3_month"
    pair = gauges[[ca, cb]].dropna()
    ratio = pair[cb].sum() / pair[ca].sum()
    yr = pair.groupby(pair.index.year).sum()
    ratios = yr[cb] / yr[ca]
    mo = pair.groupby(pair.index.month).sum()
    monthly_ratios = mo[cb] / mo[ca]
    if len(pair) != 47 or len(master[[ca, cb]].dropna()) != 11:
        raise ValueError("Sefidrud source support changed; review protocol")
    sa, sb, sx = master[ca], master[cb], master.runoff_sefirdroor_km3_proxy
    ratio_cases = {"pooled_47_months": ratio, **{f"ratio_{y}": r for y, r in ratios.items()},
                   "seasonal_ratio": pd.Series(monthly_ratios.reindex(master.index.month).values, index=master.index)}
    sefid = {}
    continuous = {}
    adjustment_rows = []
    for name, r in ratio_cases.items():
        target = complete_tributaries(sa, sb, r)
        pred, info, j = fit(sx, target)
        continuous[name] = pred
        for extension, end in (("recent_complete", "2015-12-01"),
                               ("through_201609", "2016-09-01"),
                               ("unadjusted", None)):
            hybrid, adjustment = sefidrud_extension(target, pred, end)
            key = name if extension == "recent_complete" else name + "__extension_" + extension
            sefid[key] = hybrid
            adjustment_rows.append({"variant": key, **adjustment})
        meta.append({"model": "sefidrud_" + name, **info})
        if name == "pooled_47_months":
            s_j = j
    # Test historical ratio transport by leaving out entire overlap years.
    for year in ratios.index:
        tr, te = pair.loc[pair.index.year != year], pair.loc[pair.index.year == year]
        r = tr[cb].sum() / tr[ca].sum()
        err = te[ca] * r - te[cb]
        diagnostics.append({"model": "sefidrud_leave_one_year_out_ratio", "test_start_year": int(year),
                            "n_test_months": len(te), "relative_volume_bias": float(err.sum()/te[cb].sum()),
                            "rmse_km3_month": float(np.sqrt(np.mean(err**2))),
                            "scope": "historical tributary-ratio transport, not future mouth validation"})
    other = master[[f"inflow_{b}_km3_best" for b in NONVOLGA if b not in ("ural", "sefirdroor")]].sum(axis=1, min_count=5)
    variants = {f"ural_{u}__sefid_{s}": other + us + ss for (u, us), (s, ss) in itertools.product(ural.items(), sefid.items())}
    primary_name = "ural_kushum_only__sefid_pooled_47_months"
    # All comparisons use the corrected ERA5-Land predictors.
    steps = {"before_repairs": master.estimated_nonvolga_inflow_km3,
             "ural_only": other + primary_u + master.inflow_sefirdroor_km3_best,
             "sefidrud_only": other + master.inflow_ural_km3_best + sefid["pooled_47_months"],
             "both_repairs": variants[primary_name]}
    step_table = pd.DataFrame({k: period_values(v) for k, v in steps.items()}).rename_axis("period")
    rng = np.random.default_rng(20261103)
    boot = {"ural": [], "sefidrud": []}
    for _ in range(n_boot):
        boot["ural"].append(period_values(year_cluster_fit(u_j, x, rng)))
        picked = rng.choice(ratios.index.values, len(ratios), replace=True)
        ratio_boot = yr.loc[picked, cb].sum() / yr.loc[picked, ca].sum()
        target = complete_tributaries(sa, sb, ratio_boot)
        j = pd.concat([sx.rename("x"), target.rename("y")], axis=1).dropna()
        pred_boot = year_cluster_fit(j, sx, rng)
        hybrid_boot, _ = sefidrud_extension(target, pred_boot, "2015-12-01")
        boot["sefidrud"].append(period_values(hybrid_boot))
    sd = {key: pd.DataFrame(values).std(ddof=1) for key, values in boot.items()}
    info = {"sefidrud_ratio_pooled": float(ratio), "sefidrud_overlap_months": len(pair),
            "sefidrud_ratio_years": {str(y): float(r) for y, r in ratios.items()},
            "ural_transfer_overlap_months": len(pairs), "ural_transfer_m3s_slope": float(b),
            "ural_transfer_m3s_intercept": float(a), "bootstrap_replicates": n_boot,
            "bootstrap_seed": 20261103, "primary_variant": primary_name,
            "sefidrud_target_last_month": str(target.last_valid_index().date()),
            "sefidrud_one_tributary_months": int((sa.notna() ^ sb.notna()).sum()),
            "sefidrud_extension_cases": adjustment_rows}
    primary_target = complete_tributaries(sa, sb, ratio)
    for start, end in (("1993-01", "2002-12"), ("2003-01", "2010-12"),
                       ("1996-01", "2004-12"), ("2011-01", "2015-12"),
                       ("2011-01", "2016-09")):
        paired = pd.concat([primary_target.rename("target"),
                            continuous["pooled_47_months"].rename("model")], axis=1).loc[start:end].dropna()
        diagnostics.append({"model": "sefidrud_completed_target_vs_continuous_model",
                            "first_month": start, "last_month": end, "n_test_months": len(paired),
                            "completed_target_annualized_km3_year": float(paired.target.mean()*12),
                            "continuous_model_annualized_km3_year": float(paired.model.mean()*12),
                            "scope": "Matched-month annualized rate; 2016 is partial, not a complete calendar-year mean"})
    info["sefidrud_continuous_model_periods"] = period_values(continuous["pooled_47_months"]).to_dict()
    return variants, primary_name, step_table, pd.DataFrame(meta), pd.DataFrame(diagnostics), sd, info, ural, sefid


def sea_rates(master):
    """Matched polygon means; MERRA-2 PRECTOTCORR is deliberately not loaded."""
    import geopandas as gpd
    import xarray as xr
    from pyproj import Transformer
    from shapely.geometry import box
    from shapely.ops import transform
    from docs.volga_validation.decision_evidence import stack, month_start
    poly = gpd.read_file(ROOT / "data/CaspianSea.gpkg").to_crs(4326).geometry.union_all()
    project = Transformer.from_crs(4326, 6933, always_xy=True).transform

    def mean(ds, var, dx, dy):
        weights = np.array([[transform(project, box(x-dx, y-dy, x+dx, y+dy).intersection(poly)).area
                             for x in ds.lon.values] for y in ds.lat.values])
        values = ds[var].transpose("time", "lat", "lon").values
        selected = weights > 0
        if not np.isfinite(values[:, selected]).all():
            raise ValueError(f"Missing {var} inside Caspian polygon")
        # Avoid NaN*0 outside polygon; no silent spatial renormalization.
        arr = (values[:, selected] * weights[selected]).sum(axis=1) / weights.sum()
        return pd.Series(arr, index=month_start(ds))

    merra = stack("data/merra2/MERRA2_*.tavgM_2d_flx_Nx.*.nc4")
    mp, me = (mean(merra, v, .3125, .25) for v in ("PRECTOT", "EVAP"))
    mp = mp * mp.index.days_in_month * 86400 / 10  # kg/m2/s -> cm/month
    me = me * me.index.days_in_month * 86400 / 10
    gpcp = stack("data/gpcp-v3.3/GPCPMON_L3_*.nc4")
    gp = mean(gpcp, "sat_gauge_precip", .25, .25)
    gp = gp * gp.index.days_in_month / 10  # mm/day -> cm/month
    ncep = read_monthly(ROOT / "output/remaining_methodology_review/atmospheric_paired_monthly.csv")
    rates = pd.DataFrame({"era5": master.pe_sea_cm, "merra2": mp-me,
                          "gpcp_era5_evap": gp+master.e_sea_cm,
                          "gpcp_merra2_evap": gp-me, "ncep": ncep.polygon_pe_cm}).reindex(DATES)
    if rates.isna().any().any():
        raise ValueError("Incomplete atmospheric comparison")
    fluxes = rates.mul(master.caspian_area_km2.reindex(DATES) * 1e-5, axis=0)
    expected = {"era5": -42.084, "merra2": -37.896, "gpcp_era5_evap": -24.310, "gpcp_merra2_evap": -35.405, "ncep": 10.9}
    for name, value in expected.items():
        if abs(period_values(fluxes[name])[DELTA] - value) > (.06 if name == "ncep" else .01):
            raise ValueError(f"Atmospheric control mismatch: {name}")
    return rates, fluxes


def storage_cases(master):
    curve = pd.read_csv(ROOT / "output/source_layers/gebco_caspian_hypsometry_curve.csv")
    lv, vol, area = (curve[c].values for c in ("level_m", "volume_km3", "area_km2"))
    levels = master.caspian_level_m.loc["1992-12":"2024-12"]
    if levels.isna().any():
        raise ValueError("Missing storage states")
    bands = np.floor(lv).astype(int)
    centers = np.unique(bands) + .5
    a_band = np.array([area[bands == b].mean() for b in np.unique(bands)])
    smooth_a = np.interp(lv, centers, a_band)
    smooth_v = vol[0] + np.r_[0, np.cumsum(.5 * (smooth_a[1:]+smooth_a[:-1]) * np.diff(lv) / 1000)]
    def evaluate(h, v, a):
        if h.min() < lv.min() or h.max() > lv.max():
            raise ValueError("Hypsometry extrapolation not allowed")
        volume = pd.Series(np.interp(h, lv, v), index=h.index)
        ar = pd.Series(np.interp(h, lv, a), index=h.index)
        return volume.diff().reindex(DATES), ar.reindex(DATES)
    cases = {"primary": (master.caspian_storage_change_km3.reindex(DATES), master.caspian_area_km2.reindex(DATES))}
    for off in (-1., -.5, .5, 1.):
        cases[f"datum_{off:+.1f}m"] = evaluate(levels+off, vol, area)
    cases["smoothed_hypsometry"] = evaluate(levels, smooth_v, smooth_a)
    other = read_monthly(ROOT / "output/methodology/altimetry_dahiti_vs_grealm_monthly.csv")
    # Product mean datum alignment does not remove time-dependent differences.
    alignment_cm = (other.dahiti_cm-other.grealm_cm).loc["1993":"2002"].mean()
    h = (other.grealm_cm + alignment_cm).reindex(levels.index) / 100
    # No interpolation across missing states; only required period endpoints enter this diagnostic.
    grealm = {}
    for label, (a, b) in PERIODS.items():
        ends = h.reindex(pd.to_datetime([f"{a-1}-12-01", f"{b}-12-01"]))
        if ends.isna().any():
            raise ValueError("Missing G-REALM storage endpoints")
        grealm[label] = float(np.diff(np.interp(ends, lv, vol))[0] / (b-a+1))
    grealm[DELTA] = grealm["2018-2024"] - grealm["1993-2002"]
    sem = read_monthly(ROOT / "output/methodology/altimetry_dahiti_monthly_sem.csv").sem_cm
    sigma_v = sem * master.caspian_area_km2 / 1e5
    coefficients = {}
    for label, (a, b) in PERIODS.items():
        coefficients[label] = {pd.Timestamp(f"{a-1}-12-01"): -1/(b-a+1), pd.Timestamp(f"{b}-12-01"): 1/(b-a+1)}
    coefficients[DELTA] = {**coefficients["2018-2024"], **{k: -v for k,v in coefficients["1993-2002"].items()}}
    std = {}
    for label, weights in coefficients.items():
        sig = sigma_v.reindex(weights.keys())
        if sig.isna().any():
            raise ValueError("Missing endpoint SEM")
        std[label] = math.sqrt(sum((weights[k]*sig[k])**2 for k in weights))
    return cases, pd.Series(grealm), pd.Series(std), float(alignment_cm)


def all_scenarios(vm, nv, rates, storage, grealm):
    v = {k: period_values(s) for k, s in vm.items() if k != "reconstruction_check"}
    n = {k: period_values(s) for k, s in nv.items()}
    rows = []
    for sname in list(storage) + ["grealm_endpoint_comparison"]:
        ds, area = storage.get(sname, storage["primary"])
        sv = grealm if sname == "grealm_endpoint_comparison" else period_values(ds)
        for pname in [c for c in rates if c != "ncep"]:
            pe = period_values(rates[pname] * area * 1e-5)
            for vname, nname in itertools.product(v, n):
                total = v[vname] + n[nname]
                residual = sv - pe - total
                for period in sv.index:
                    rows.append({"storage_case": sname, "pe_case": pname, "volga_case": vname,
                                 "nonvolga_case": nname, "period": period, "storage": sv[period],
                                 "sea_pe": pe[period], "volga": v[vname][period], "nonvolga": n[nname][period],
                                 "river": total[period], "residual": residual[period]})
    scenarios = pd.DataFrame(rows)
    # Check the contrast is formed WITHIN each coherent scenario.
    keys = ["storage_case", "pe_case", "volga_case", "nonvolga_case"]
    pivot = scenarios.pivot(index=keys, columns="period", values="residual")
    np.testing.assert_allclose(pivot[DELTA], pivot["2018-2024"]-pivot["1993-2002"], atol=1e-10, rtol=0)
    return scenarios


def outlet_evidence(master):
    ext = pd.read_csv(ROOT / "data/validation/external_observations/caspian_small_rivers_external.csv")
    obs = ext.loc[ext.river.eq("Terek") & ext.value_type.eq("observed")].copy()
    obs["year"] = pd.to_numeric(obs.year, errors="raise")
    if obs.year.duplicated().any():
        raise ValueError("Duplicate Terek reference year")
    sulak = float(ext.loc[ext.river.eq("Sulak"), "value_km3_year"].iloc[0])
    modeled = period_values(master.inflow_terek_km3_best + master.inflow_sulak_km3_best)["2018-2024"]
    evidence = {}
    for cutoff in (2024, 2025):
        selected = obs.loc[obs.year.le(cutoff)]
        values = selected.value_km3_year
        gap = float(values.mean() + sulak - modeled)
        relative_range = float((values.max() - values.min()) / values.mean())
        if gap <= 0:
            raise ValueError("Outlet evidence changed: review scale assumption")
        evidence[str(cutoff)] = {"years": selected.year.astype(int).tolist(),
                                "terek_mean_km3_year": float(values.mean()),
                                "terek_min_km3_year": float(values.min()),
                                "terek_max_km3_year": float(values.max()),
                                "reference_gap_km3_year": gap,
                                "terek_relative_range": relative_range,
                                "change_allowance_km3_year": gap * relative_range}
    return {**evidence["2025"], "excluding_preliminary_2025": evidence["2024"],
            "sulak_reference_km3_year": sulak, "modeled_recent_sum_km3_year": modeled,
            "scope": "Sparse Terek annual mean plus upstream Sulak reference; not mouth observations or a statistical bound",
            "legacy_whole_level_stress_km3_year": 15.0}


def coupled_area_table(rates, storage):
    """Matched area effect within each product, not a difference of extrema."""
    rows = []
    for sname, (ds, area) in storage.items():
        for pname in rates:
            values = period_values(rates[pname] * area * 1e-5)
            reference = period_values(rates[pname] * storage["primary"][1] * 1e-5)
            for period in values.index:
                rows.append({"storage_case": sname, "product": pname, "period": period,
                             "sea_pe_km3_year": values[period],
                             "area_effect_km3_year": values[period] - reference[period],
                             "storage_km3_year": period_values(ds)[period],
                             "role": "separate NCEP diagnostic" if pname == "ncep" else "selected sensitivity"})
    return pd.DataFrame(rows)


def uncertainty(primary, vm, nv, rates, storage, grealm, storage_sem, boot_sd, ural, sefid, primary_nv, scenarios, master):
    p = primary.apply(period_values)
    v = pd.DataFrame({k: period_values(s) for k, s in vm.items() if k != "reconstruction_check"})
    pe = pd.DataFrame({k: period_values(rates[k]*storage["primary"][1]*1e-5) for k in rates if k != "ncep"})
    st = pd.DataFrame({k: period_values(s[0]) for k,s in storage.items()})
    st["grealm_endpoint_comparison"] = grealm
    ns = pd.DataFrame({k: period_values(s) for k,s in nv.items()})
    u = pd.DataFrame({k: period_values(s) for k,s in ural.items()})
    sf = pd.DataFrame({k: period_values(s) for k,s in sefid.items()})
    outlet = outlet_evidence(master)
    area_effects = coupled_area_table(rates.drop(columns="ncep"), storage)
    rows = []
    def row(period, name, central, low, high, sd=np.nan, kind="source/model scenario range, not CI", note=""):
        rows.append({"period": period, "component": name, "central_km3_year": central,
                     "range_low_km3_year": low, "range_high_km3_year": high,
                     "conditional_standard_deviation_km3_year": sd,
                     "range_type": kind, "interpretation": note})
    for period in p.index:
        row(period, "Volga", p.loc[period,"volga"], v.loc[period].min(), v.loc[period].max(),
            note="Three observation-source choices; own baseline for each. Gauge/source/digitization errors not fully quantified.")
        row(period, "Sea P-E", p.loc[period,"sea_pe"], pe.loc[period].min(), pe.loc[period].max(),
            note="ERA5, MERRA-2 PRECTOT-EVAP, GPCP with either evaporation; common primary area. NCEP separately.")
        coupled = area_effects.loc[area_effects.period.eq(period)]
        row(period, "Sea P-E including area sensitivities", p.loc[period,"sea_pe"],
            coupled.sea_pe_km3_year.min(), coupled.sea_pe_km3_year.max(),
            kind="source range including prescribed alignment/hypsometry sensitivities, not CI",
            note="Same coupled areas as residual scenarios; includes chosen ±0.5/±1 m tests, not measured datum-error bounds.")
        row(period, "Area effect on sea P-E", 0., coupled.area_effect_km3_year.min(),
            coupled.area_effect_km3_year.max(), kind="paired within-product sensitivity, not additive independent uncertainty",
            note="Difference from each product's own primary-area result; already included in the coupled P-E row.")
        row(period, "Storage", p.loc[period,"storage"], st.loc[period].min(), st.loc[period].max(), storage_sem[period],
            note="Range: datum, hypsometry, G-REALM. SD: within-month endpoint SEM propagation only; independent endpoint errors assumed.")
        row(period, "Non-Volga repair models", p.loc[period,"nonvolga"], ns.loc[period].min(), ns.loc[period].max(),
            note="Crossed Ural and Sefidrud alternatives; excludes unmeasured reaches and future forcing/management errors.")
        row(period, "Ural model", u.loc[period,"kushum_only"], u.loc[period].min(), u.loc[period].max(), boot_sd["ural"][period],
            note="SD: whole-year calibration cluster bootstrap; gauge-scale conditional model, not mouth-flow uncertainty.")
        row(period, "Sefidrud model", sf.loc[period,"pooled_47_months"], sf.loc[period].min(), sf.loc[period].max(), boot_sd["sefidrud"][period],
            note="Completed target first; adjusted or unadjusted extension after Sep 2016. SD conditional on primary extension and 4 ratio-year clusters; not mouth-flow uncertainty.")
        primary_area = scenarios.loc[scenarios.period.eq(period) & scenarios.storage_case.eq("primary"), "residual"]
        row(period, "Residual primary storage and area", p.loc[period,"residual"], primary_area.min(), primary_area.max(),
            note="Crossed atmospheric/Volga/river alternatives only; no datum, smoothing or alternative-altimetry sensitivity.")
        selected = scenarios.loc[scenarios.period.eq(period), "residual"]
        row(period, "Residual selected scenarios", p.loc[period,"residual"], selected.min(), selected.max(),
            note="Includes prescribed alignment/hypsometry and altimetry sensitivities, coupled area/storage changes. No RSS or probability. Excludes outlet/delivery sensitivities.")
        if period == DELTA:
            allowance = outlet["change_allowance_km3_year"]
            row(period, "Outlet variability allowance on change", 0., -allowance, allowance,
                kind="conditional empirical-scale sensitivity, not measured bound or CI",
                note="Missing level scale times sparse Terek relative range, including preliminary 2025 context. Not included in selected residual range; combined result in supplement.")
    return pd.DataFrame(rows), outlet


def supplementary_stresses(scenarios, sefid, outlet):
    """Hypothetical delivery extremes and conditional variability kept out of Table 2."""
    sf = pd.DataFrame({k: period_values(s) for k, s in sefid.items()})
    allowance = outlet["legacy_whole_level_stress_km3_year"]
    rows = []
    for period in [*PERIODS, DELTA]:
        # Apply delivery loss to the SAME Sefidrud model in each coherent case;
        # do not add a primary-model loss to extrema from a different model.
        cases = scenarios.loc[scenarios.period.eq(period)]
        sefid_names = cases.nonvolga_case.str.split("__sefid_", n=1).str[1]
        if period == DELTA:
            lost_base = sefid_names.map(sf.loc["1993-2002"])
            lost_recent = sefid_names.map(sf.loc["2018-2024"])
            stress_low = cases.residual - allowance - lost_base
            stress_high = cases.residual + allowance + lost_recent
        else:
            lost = sefid_names.map(sf.loc[period])
            stress_low = cases.residual - allowance
            stress_high = cases.residual + lost
        if stress_low.isna().any() or stress_high.isna().any():
            raise ValueError("Unmatched Sefidrud stress model")
        rows.append({"period": period, "case": "legacy_whole_level_plus_zero_full_delivery",
                     "range_low_km3_year": stress_low.min(), "range_high_km3_year": stress_high.max(),
                     "interpretation": "Hypothetical ±15 level-change and independent zero/full upstream delivery; unsupported as likely epoch changes, not CI"})
        if period == DELTA:
            for label, evidence in (("including_preliminary_2025_context", outlet),
                                    ("excluding_2025_context", outlet["excluding_preliminary_2025"])):
                amount = evidence["change_allowance_km3_year"]
                rows.append({"period": period, "case": "selected_plus_outlet_variability_" + label,
                             "range_low_km3_year": cases.residual.min() - amount,
                             "range_high_km3_year": cases.residual.max() + amount,
                             "interpretation": "Conditional on transfer of observed Terek relative range to unmeasured flow; not a measured bound or statistical interval"})
    return pd.DataFrame(rows)


def scenario_annual_envelope(vm, nv, rates, storage):
    vv = pd.DataFrame({k: annual(s) for k,s in vm.items() if k != "reconstruction_check"})
    nn = pd.DataFrame({k: annual(s.reindex(DATES)) for k,s in nv.items()})
    atmos_storage = {}
    for sk, (ds, area) in storage.items():
        for pk in rates.columns.drop("ncep"):
            atmos_storage[sk+"_"+pk] = annual(ds-rates[pk]*area*1e-5)
    ss = pd.DataFrame(atmos_storage)
    return pd.DataFrame({"selected_scenario_low": ss.min(axis=1)-vv.max(axis=1)-nn.max(axis=1),
                         "selected_scenario_high": ss.max(axis=1)-vv.min(axis=1)-nn.min(axis=1)})


def write_csv(frame, out, name, index=True):
    frame.to_csv(out/name, index=index, float_format="%.10g")


def table_markdown(frame, columns=None):
    f = frame if columns is None else frame[columns]
    rows = ["| " + " | ".join(map(str,f.columns)) + " |", "|"+"---|"*len(f.columns)]
    for values in f.itertuples(index=False, name=None):
        rows.append("| " + " | ".join("" if pd.isna(v) else f"{v:.2f}" if isinstance(v,(float,np.floating)) else str(v) for v in values) + " |")
    return "\n".join(rows)


def render_figures(out, primary, table1, unc, atm, envelope, vm, nv_before, master):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                         "axes.spines.right":False, "svg.fonttype":"none", "pdf.fonttype":42,
                         "axes.unicode_minus":True})
    figures = out/"figures"
    figures.mkdir()
    ann = primary[CORE].apply(annual)
    captions = []
    with PdfPages(figures/"budget_revision_figures.pdf") as pdf:
        def save(fig, name, caption):
            fig.savefig(figures/(name+".png"), dpi=220, bbox_inches="tight")
            fig.savefig(figures/(name+".svg"), bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            captions.append({"figure":name,"caption":caption})
            plt.close(fig)
        fig, axes = plt.subplots(1,2,figsize=(12.6,5.4),gridspec_kw={"width_ratios":[1.15,1]},layout="constrained")
        colors = {"storage":"#222222","sea_pe":"#4477AA","volga":"#228833","nonvolga":"#CCBB44","residual":"#AA3377"}
        for key in colors:
            axes[0].plot(range(4),table1.loc[list(PERIODS),key],"o-",color=colors[key],label={"sea_pe":"Sea P-E","volga":"Volga","nonvolga":"Non-Volga","storage":"Storage change","residual":"Residual"}[key])
        axes[0].axhline(0,color=".7",lw=.7)
        axes[0].set_xticks(range(4),list(PERIODS),rotation=20)
        axes[0].set(ylabel="Period mean (km³/year)", title="(a) Working water budget")
        axes[0].legend(fontsize=8,loc="upper right",bbox_to_anchor=(1,.86))
        labels = [("storage","Storage","Storage"),("volga","Volga","Volga"),("sea_pe","Sea P-E","Sea P-E including area sensitivities"),
                  ("nonvolga","Non-Volga","Non-Volga repair models"),("residual","Residual","Residual selected scenarios")]
        for y,(key,label,ukey) in enumerate(labels):
            q=unc.loc[(unc.period==DELTA)&(unc.component==ukey)].iloc[0]
            point=table1.loc[DELTA,key]
            axes[1].errorbar(point, y, xerr=[[point-q.range_low_km3_year], [q.range_high_km3_year-point]],
                             fmt="o", color=colors[key], markersize=3, capsize=5, elinewidth=2)
            axes[1].annotate(f"{point:+.1f}".replace("-", "−"),(point,y),xytext=(0,9),textcoords="offset points",ha="center",fontsize=9)
        axes[1].set_yticks(range(5),[x[1] for x in labels])
        axes[1].invert_yaxis()
        axes[1].axvline(0,color=".5",lw=.8)
        axes[1].set(xlabel="Recent minus baseline (km³/year)",title="(b) 2018-2024 minus 1993-2002")
        axes[1].text(.02,-.18,"Lines: selected source/model ranges, not confidence intervals.\nNCEP and outlet-flow stress tests are reported separately.",transform=axes[1].transAxes,fontsize=8)
        save(fig,"fig_budget_periods","Four-period working budget and recent-minus-baseline changes. Non-Volga terms remain gauge/reservoir-scale estimates. Horizontal lines show selected scenario ranges, not confidence intervals; they exclude NCEP and outlet/delivery stress tests.")

        fig,axes=plt.subplots(2,1,figsize=(11.5,7),layout="constrained")
        axes[0].fill_between(ann.index,envelope.selected_scenario_low,envelope.selected_scenario_high,color="#4477AA",alpha=.17,label="Selected pointwise scenario range (not CI)")
        axes[0].plot(ann.index,ann.residual,color="#AA3377",label="Primary annual residual")
        axes[0].set(ylabel="Residual (km³/year)",title="(a) Annual residual after river repairs")
        axes[0].legend(fontsize=9,loc="upper left")
        axes[1].plot(primary.index,primary.residual,color="#AA3377",lw=.6,alpha=.7,label="Monthly residual")
        axes[1].plot(primary.index,primary.residual.rolling(12,min_periods=12).mean(),color="#222222",lw=1.4,label="12-month mean")
        axes[1].set(ylabel="Residual (km³/month)",title="(b) Monthly diagnostic; Volga allocation is modeled")
        axes[1].legend(fontsize=9,loc="lower left")
        for ax in axes:
            ax.axhline(0,color=".4",lw=.7)
            ax.grid(alpha=.15)
        save(fig,"fig_residual","Residual = storage - sea P-E - river inflow. Annual shading is a pointwise selected-scenario envelope, excluding G-REALM endpoint-only comparisons and structural stress tests. Monthly Volga is the annual composite allocated by reconstructed seasonality, not a monthly observed record.")

        fig,axes=plt.subplots(2,1,figsize=(11.5,6.5),sharex=True,layout="constrained")
        va=pd.DataFrame({k:annual(s) for k,s in vm.items() if k!="reconstruction_check"})
        axes[0].fill_between(va.index,va.min(axis=1),va.max(axis=1),color="#228833",alpha=.17,label="Observation-source spread")
        axes[0].plot(ann.index,ann.volga,color="#228833",label="Published composite (primary)")
        axes[0].plot(ann.index,annual(vm["reconstruction_check"]),color="#EE7733",ls="--",label="Frozen reconstruction (check)")
        axes[0].set(ylabel="Volga (km³/year)",title="(a) Main Volga series and independent reconstruction")
        axes[0].legend(fontsize=8,loc="upper right",ncol=1)
        axes[1].plot(ann.index,ann.nonvolga,color="#4477AA",label="Repaired non-Volga working estimate")
        axes[1].plot(ann.index,annual(nv_before.reindex(DATES)),color=".5",ls="--",label="Before repairs")
        axes[1].set(ylabel="Non-Volga (km³/year)",title="(b) Gauge-scale non-Volga estimate; outlet flow incompletely measured")
        axes[1].legend(fontsize=8,loc="upper right")
        for ax in axes: ax.grid(alpha=.15)
        save(fig,"fig_river_inflow","Annual Volga composite (Lahijani to 2021; Ginzburg 2022-2024), alternative observation sources and unchanged frozen reconstruction. Non-Volga comparison isolates repairs of the Ural station splice and Sefidrud partial tributary sum. Neither non-Volga line is a fully observed mouth-flow total.")

        fig,ax=plt.subplots(figsize=(10,4.8),layout="constrained")
        at=atm.loc[atm.period.eq(DELTA)].set_index("product")
        names={"era5":"ERA5 (primary)","merra2":"MERRA-2 PRECTOT - EVAP","gpcp_era5_evap":"GPCP P - ERA5 evaporation","gpcp_merra2_evap":"GPCP P - MERRA-2 evaporation","ncep":"NCEP/NCAR (separate diagnostic)"}
        for y,k in enumerate(names):
            val=at.loc[k,"sea_pe_km3_year"]
            ax.barh(y,val,color="#EE7733" if k=="ncep" else "#4477AA",height=.6)
            ax.text(val+(1 if val>=0 else -1),y,f"{val:+.1f}".replace("-", "−"),ha="left" if val>=0 else "right",va="center")
        ax.set_yticks(range(5),names.values())
        ax.invert_yaxis()
        ax.axvline(0,color=".3",lw=.8)
        ax.set(xlim=(-52,20),xlabel="P-E change (km³/year)",title="2018-2024 minus 1993-2002, matching dynamic sea area")
        save(fig,"fig_pe_comparison","Atmospheric contrasts use the same periods and monthly area convention. GPCP substitutes precipitation only. MERRA-2 uses PRECTOT, not PRECTOTCORR. NCEP's opposite sign is retained; its coarse mixed land/water support is a limitation.")

        full=master.loc["1992-12":"2026-02",["caspian_level_m","caspian_volume_km3"]].dropna()
        fig,axes=plt.subplots(2,1,figsize=(11.5,6.3),sharex=True,layout="constrained")
        axes[0].plot(full.index,full.caspian_level_m,color="#4477AA")
        axes[0].set(ylabel="Level (m, source datum)",title="Independent sea-level analysis through February 2026")
        axes[1].plot(full.index,full.caspian_volume_km3-full.caspian_volume_km3.iloc[0],color="#222222")
        axes[1].set(ylabel="Volume anomaly (km³)")
        for ax in axes:
            ax.axvspan(pd.Timestamp("2025-01-01"),pd.Timestamp("2026-02-28"),color=".85",alpha=.7)
            ax.grid(alpha=.15)
        axes[0].text(.99,.93,"Shaded: level/volume only, outside revised budget",ha="right",transform=axes[0].transAxes,fontsize=8)
        save(fig,"fig_sea_level_storage","Unchanged altimetry/hypsometry series through February 2026. The shaded 2025-2026 interval is not included in the revised annual budget or its main contrast.")
    write_csv(pd.DataFrame(captions),out,"figure_captions.csv",False)


def input_paths():
    fixed=[MASTER, GAUGES, ZIP, CORRECTED/"table1_period_budget.csv",
           ROOT/"data/discharge/grdc_caspian_rivers_monthly/grdc_large_region_monthly.nc",
           ROOT/"docs/budget_revision/README.md", ROOT/"docs/budget_revision/PROTOCOL.md", Path(__file__),
           ROOT/"docs/volga_validation/frozen_inputs.json", ROOT/"output/methodology/calibration_metrics_full.csv",
           ROOT/"output/caspian_runoff_proxy_calibration.csv", ROOT/"docs/volga_validation/decision_evidence.py",
           ROOT/"output/volga_post2010_validation/figure5_20261025/volga_annual_1993_2025.csv",
           ROOT/"output/source_layers/gebco_caspian_hypsometry_curve.csv",
           ROOT/"output/methodology/altimetry_dahiti_monthly_sem.csv",
           ROOT/"output/methodology/altimetry_dahiti_vs_grealm_monthly.csv",
           ROOT/"output/remaining_methodology_review/atmospheric_paired_monthly.csv",
           ROOT/"data/validation/external_observations/caspian_small_rivers_external.csv",ROOT/"data/CaspianSea.gpkg"]
    return fixed+sorted(ROOT.glob("data/merra2/MERRA2_*.tavgM_2d_flx_Nx.*.nc4"))+sorted(ROOT.glob("data/gpcp-v3.3/GPCPMON_L3_*.nc4"))


def report(out, t1, t2, steps, atmosphere, control, info, outlet, scenarios, checks):
    simple=t1.loc[list(PERIODS)+[DELTA],CORE].reset_index(names="period")
    small=t2[["component","central_km3_year","range_low_km3_year","range_high_km3_year","conditional_standard_deviation_km3_year"]]
    text=f"""# Revised Caspian water budget 4 November 2026 (v4)

Primary annual Volga: published composite, 1993–2024. Main contrast: 2018–2024
minus 1993–2002. The Volga calibration and previous results are unchanged.
The independent sea-level series remains available through February 2026.

## Table 1

All values are km³/year. Non-Volga and total inflow are working estimates with
incomplete gauge-to-mouth coverage, not fully measured sea inflows.

{table_markdown(simple)}

## Table 2

Main-contrast uncertainty components, km³/year. Ranges and conditional standard
deviations are DIFFERENT quantities. No combined residual sigma or closure
significance is asserted. Full definitions are in table2_uncertainty_components.csv;
all four periods are in uncertainty_by_period.csv.

{table_markdown(small)}

## Mandatory controls and repairs

Before repairs: Volga {control['volga_change_km3_year']:+.8f}; residual
{control['residual_change_km3_year']:+.8f} km³/year. Both required controls pass.

Non-Volga repair effects:

{table_markdown(steps.reset_index())}

Ural uses the 120 Kushum calibration months (1979–1988), never the unadjusted
station splice. The alternative transfer uses {info['ural_transfer_overlap_months']}
historical paired months, evaluated on a held-out chronological tail. Both
remain gauge-scale extrapolations, not validated mouth estimates.

Sefidrud: {info['sefidrud_overlap_months']} common months in the full station
archive, 1976–1979, give a paired-volume tributary ratio of
{info['sefidrud_ratio_pooled']:.5f}. This is more support than the 11 months
inside the old calibration window, but only four historical years. Both actual
tributaries take precedence when present; otherwise the missing one is estimated,
not zero. In 442 of 453 calibration months only Shahrud is measured, so the
completed total is then Shahrud times {1+info['sefidrud_ratio_pooled']:.5f}.
The completed target is used directly through September 2016. Thereafter the
runoff relationship is multiplied by the 2011–2015 matched-volume ratio,
{info['sefidrud_extension_cases'][0]['adjustment_factor']:.5f}. Five complete years
are used: 2016 is incomplete and is not treated as a full year. Alternatives
include adjustment over January 2011–September 2016 and no adjustment of the
post-record model. All retain the available completed target. Persistence of
the adjustment after 2016 is an assumption, not a validation. This repair does
not identify the cause of the model/target discrepancy as water use.
The target measures the tributary-sum/reservoir-inflow scale. Unknown reservoir
operation, diversions and downstream gains/losses prevent a verified mouth series.
JICA reservoir-inflow means are not misused as mouth-flow bounds. Sharifi et al.
(2024), Table 5, report an Astaneh change over different periods, not an annual
series or an interchangeable constraint on this study's epochs
([primary source](https://pmc.ncbi.nlm.nih.gov/articles/PMC11176795/)).

Terek/Sulak are NOT multiplied by drainage-area ratios. The available reference
flows imply a gap of about {outlet['reference_gap_km3_year']:.1f} km³/year relative
to the recent modeled sum. The Terek reference is the mean of nine available
years ({outlet['terek_mean_km3_year']:.2f}), not the maximum; Sulak's
{outlet['sulak_reference_km3_year']:.2f} is a historical reference upstream of
diversions. Preliminary 2025 enters only this contextual scale, not the budget.
The change sensitivity is ±{outlet['change_allowance_km3_year']:.2f} km³/year:
the missing level scale times Terek's observed relative peak-to-trough range.
Excluding preliminary 2025 gives a Terek mean of
{outlet['excluding_preliminary_2025']['terek_mean_km3_year']:.2f} and an allowance
of ±{outlet['excluding_preliminary_2025']['change_allowance_km3_year']:.2f}.
This assumes comparable relative variability in unmeasured reaches; it is not
an observed epoch-change bound or confidence interval. No baseline Terek series
or annual Sulak series establishes cancellation. CASPCOM's different river set
ends in 2018 and does not constrain the complete recent epoch. The old ±15 and
zero/full-delivery extremes are supplementary hypothetical tests only, not Table 2.

## Atmospheric comparison

Matching periods and primary dynamic area; residuals use the repaired rivers.
MERRA-2 uses PRECTOT minus EVAP. NCEP is retained as a separate diagnostic.

{table_markdown(atmosphere.loc[atmosphere.period.eq(DELTA)])}

The selected ERA5/MERRA-2/GPCP combinations are neither independent samples nor
a confidence interval. NCEP's opposite sign is not removed. These data support
comparable Volga and atmospheric changes under the selected products, not an
unconditional ranking across every reanalysis.

## How to interpret uncertainty

- Volga spread contains observation-source alternatives, not the reconstruction.
- Each source is used in both epochs before taking its change. The residual
  scenario range enumerates {scenarios.drop_duplicates(['storage_case','pe_case','volga_case','nonvolga_case']).shape[0]}
  coherent combinations; it does not subtract unrelated period extrema.
- Storage SEM propagates measured within-month dispersion at the actual
  December endpoints and divides by the period length. It assumes independent
  endpoint errors and omits shared measurement systematics. Datum offsets and
  smoothed hypsometry are separate nonprobabilistic sensitivities. Their sea-area
  effects are coupled to atmospheric volumes. G-REALM is an endpoint-only
  storage diagnostic on the primary atmospheric-area convention.
- ±1 m is not a measured datum-error bound. The ±0.5/±1 m tests perturb alignment
  by half/one integer elevation step, motivated by GEBCO's quantization and
  heterogeneous source datums, not by a local surveyed uncertainty estimate.
  [GEBCO documentation](https://www.gebco.net/data-products-gridded-bathymetry-data/gebco2026-grid)
  does not establish a Caspian-specific ±1 m accuracy. Table 2 reports both
  primary-area and fully coupled P−E ranges. `pe_area_sensitivity.csv` separates
  area effects; `residual_range_witnesses.csv` contains complete component vectors
  at each extreme. Components add within a scenario, not across unrelated extrema.
  The primary-storage/area residual range excludes these prescribed sensitivities.
- Ural/Sefidrud bootstrap SDs condition on these model forms and historical
  relationships. They do not include all forcing, management, routing or gauge
  errors. Whole year clusters preserve within-year dependence and calendar gaps.
- `supplementary_structural_sensitivities.csv` retains the old extreme tests
  and shows the selected residual range plus the new conditional outlet allowance.
  Outlet-flow and Sefidrud-delivery stress cases are not probability intervals
  or validated bounds. Other unknown terms remain. Kara-Bogaz-Gol is omitted
  from the explicit budget and remains a possible contribution to the residual.
- Monthly Volga values are model allocations. Monthly residuals are diagnostics,
  not a monthly independent discharge validation.

## Deliverables and provenance

CSV tables, aggregate monthly and annual budgets, source/model scenarios and
five updated figures are in this folder. `figures/budget_revision_figures.pdf`
contains the five figures; individual PNG/SVG files and captions are supplied.
`checks.json` and `audit.json` record numerical checks and input/output hashes.
No individual GRDC station observations are exported. Aggregated budget terms
and fitted estimates remain derived from those data; this is not a licensing
opinion. The old Figure 5 workbook contains GRDC observations and is not copied
or certified for public redistribution by this run.

The existing paper and old root outputs have NOT been silently replaced. Update
Tables 1/2 and all budget-dependent figure/text references from this version;
keep Figure 5's frozen validation separate. No causal attribution of the Volga
decrease, complete mouth budget, fully quantified error model or exact closure
is established by this rerun.

Run: `/opt/miniconda3/envs/ds/bin/python -B docs/budget_revision/rebuild.py --out NEW_EMPTY_FOLDER`
Tests: `/opt/miniconda3/envs/ds/bin/python -B -m unittest discover -s tests`

All numerical run checks: {all(checks.values())}.
"""
    (out/"REPORT.md").write_text(text,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"output/budget_revision_20261104_v4")
    parser.add_argument("--preview-only",action="store_true")
    parser.add_argument("--bootstrap",type=int,default=1000)
    args=parser.parse_args()
    master=read_monthly(MASTER)
    va,vm,lit=references(master)
    before,control=controls(master,vm)
    print("Pre-repair controls:",control,flush=True)
    if args.preview_only:
        return
    if args.bootstrap < 100:
        raise ValueError("At least 100 bootstrap replicates required")
    out=args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing results: {out}")
    from docs.era5_land_correction.rebuild_20261025 import verify_frozen
    verify_frozen()
    paths=input_paths()
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    gauges=read_monthly(GAUGES)
    native_errors=verify_native_gauges(gauges)
    nv,key,steps,fit_meta,diagnostics,boot_sd,info,ural,sefid=repairs(master,gauges,args.bootstrap)
    print("Non-Volga repairs completed",info,flush=True)
    primary=assemble(master,vm["composite"],nv[key])
    t1=primary.apply(period_values)
    rates,fluxes=sea_rates(master)
    print("Matched atmospheric series computed",flush=True)
    storage,grealm,storage_sem,alignment=storage_cases(master)
    scenarios=all_scenarios(vm,nv,rates,storage,grealm)
    unc,outlet=uncertainty(primary,vm,nv,rates,storage,grealm,storage_sem,boot_sd,ural,sefid,key,scenarios,master)
    supplements = supplementary_stresses(scenarios, sefid, outlet)
    witnesses = []
    for period in t1.index:
        cases = scenarios.loc[scenarios.period.eq(period)]
        for name, subset in (("selected", cases), ("primary_storage_area", cases.loc[cases.storage_case.eq("primary")])):
            for direction, idx in (("minimum", subset.residual.idxmin()), ("maximum", subset.residual.idxmax())):
                witnesses.append({"range": name, "endpoint": direction, **scenarios.loc[idx].to_dict()})
    witnesses = pd.DataFrame(witnesses)
    t2=unc.loc[unc.period.eq(DELTA)].drop(columns="period")
    atmosphere=[]
    for product in fluxes:
        pe=period_values(fluxes[product])
        for period in t1.index:
            atmosphere.append({"period":period,"product":product,"sea_pe_km3_year":pe[period],
                               "residual_km3_year":t1.loc[period,"storage"]-t1.loc[period,"river"]-pe[period],
                               "role":"separate mixed-surface diagnostic" if product=="ncep" else "selected comparison"})
    atmosphere=pd.DataFrame(atmosphere)
    # Independent endpoint identity and annual/period reconciliation.
    for label,(a,b) in PERIODS.items():
        expected=(master.loc[f"{b}-12-01","caspian_volume_km3"]-master.loc[f"{a-1}-12-01","caspian_volume_km3"])/(b-a+1)
        np.testing.assert_allclose(t1.loc[label,"storage"],expected,atol=2e-6,rtol=0)
        np.testing.assert_allclose(primary[CORE].apply(annual).loc[a:b].mean(),t1.loc[label,CORE],atol=1e-10,rtol=0)
    np.testing.assert_allclose(annual(primary.volga),va["composite"],atol=1e-10,rtol=0)
    checks={"pre_repair_controls":True,"native_gauge_overlap_verified":True,"annual_allocation_conserves_composite":True,"complete_384_budget_months":len(primary)==384,
            "monthly_balance_identity":bool(np.allclose(primary.residual,primary.storage-primary.sea_pe-primary.river)),
            "december_endpoint_storage":True,"annual_period_reconciliation":True,
            "frozen_volga_calibration_unchanged":True,"ncep_opposite_sign_retained":bool(period_values(fluxes.ncep)[DELTA]>0),
            "level_analysis_ends_february_2026":master.caspian_level_cm.last_valid_index()==pd.Timestamp("2026-02-01")}
    if not all(checks.values()):
        raise AssertionError(checks)
    out.mkdir(parents=True,exist_ok=True)
    # Archive the exact code and protocol used, without copying restricted data.
    import shutil
    archive=out/"reproducibility"
    archive.mkdir()
    for src in [Path(__file__), ROOT/"docs/budget_revision/PROTOCOL.md", ROOT/"docs/budget_revision/README.md"]:
        shutil.copy2(src,archive/src.name)
    write_csv(t1.loc[list(PERIODS)].rename_axis("period"),out,"table1_period_budget.csv")
    write_csv(t1.loc[[DELTA]].rename_axis("comparison"),out,"period_changes.csv")
    write_csv(before.apply(period_values).rename_axis("period"),out,"before_repairs_control_budget.csv")
    write_csv(t2,out,"table2_uncertainty_components.csv",False)
    write_csv(unc,out,"uncertainty_by_period.csv",False)
    write_csv(supplements, out, "supplementary_structural_sensitivities.csv", False)
    write_csv(coupled_area_table(rates, storage), out, "pe_area_sensitivity.csv", False)
    write_csv(witnesses, out, "residual_range_witnesses.csv", False)
    write_csv(pd.DataFrame(info["sefidrud_extension_cases"]), out, "sefidrud_extension_parameters.csv", False)
    write_csv(pd.DataFrame({k: period_values(s) for k, s in sefid.items()}).rename_axis("period"),
              out, "sefidrud_alternative_periods.csv")
    write_csv(atmosphere,out,"pe_product_comparison.csv",False)
    write_csv(steps,out,"nonvolga_repair_effects.csv")
    write_csv(pd.DataFrame({k:period_values(v) for k,v in nv.items()}).rename_axis("period"),out,"nonvolga_alternatives.csv")
    write_csv(fit_meta,out,"nonvolga_model_coefficients.csv",False)
    write_csv(diagnostics,out,"nonvolga_transfer_diagnostics.csv",False)
    write_csv(scenarios,out,"coherent_budget_scenarios.csv",False)
    write_csv(primary.rename(columns={c:c+"_km3_month" for c in CORE}),out,"budget_monthly.csv")
    annual_budget=primary.apply(annual).rename(columns={c:c+"_km3_year" for c in CORE}).rename_axis("year")
    write_csv(annual_budget,out,"budget_annual.csv")
    alloc=pd.DataFrame({"composite_allocated_km3_month":vm["composite"],"frozen_reconstruction_km3_month":vm["reconstruction_check"],
                        "allocation_is_observed_monthly_discharge":False})
    write_csv(alloc,out,"volga_monthly_allocation.csv")
    alternatives=[]
    for name,series in vm.items():
        table=assemble(master,series,nv[key]).apply(period_values)
        for per in table.index:
            alternatives.append({"source":name,"period":per,**table.loc[per].to_dict()})
    write_csv(pd.DataFrame(alternatives),out,"volga_source_sensitivity.csv",False)
    write_csv(pd.DataFrame(va).rename_axis("year"),out,"volga_annual_sources.csv")
    write_csv(fluxes.rename(columns={c:c+"_km3_month" for c in fluxes}),out,"atmospheric_monthly.csv")
    write_csv(master.loc["1992-12":"2026-02",["caspian_level_m","caspian_volume_km3","caspian_area_km2"]],out,"sea_level_volume_through_202602.csv")
    envelope=scenario_annual_envelope(vm,nv,rates,storage)
    write_csv(envelope.rename_axis("year"),out,"annual_residual_selected_scenario_envelope.csv")
    render_figures(out,primary,t1,unc,atmosphere,envelope,vm,master.estimated_nonvolga_inflow_km3,master)
    checks["no_individual_gauge_columns_exported"]=not any("grdc_" in c.lower() or "observed_grdc" in c.lower()
        for p in out.glob("*.csv") for c in pd.read_csv(p,nrows=0).columns)
    for relative,old in hashes.items():
        if sha(ROOT/relative)!=old:
            raise AssertionError(f"Protected source changed: {relative}")
    checks["all_input_hashes_unchanged"]=True
    verify_frozen()
    (out/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    report(out,t1,t2,steps,atmosphere,control,info,outlet,scenarios,checks)
    metadata={"run_date":"2026-11-04","version":"v4","protocol":"docs/budget_revision/PROTOCOL.md","control":control,
              "repairs":info,"outlet_stress":outlet,"grealm_alignment_cm":alignment,"native_conversion_max_abs_errors":native_errors,
              "input_sha256":hashes,"output_sha256":{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
              "units":"Monthly volumes km3/month; annual and period means and contrasts km3/year",
              "no_raw_grdc_observations_exported":True,"not_a_complete_observed_mouth_budget":True}
    (out/"audit.json").write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n")
    print(t1.to_string(),flush=True)
    print("Completed",out,flush=True)


if __name__=="__main__":
    main()

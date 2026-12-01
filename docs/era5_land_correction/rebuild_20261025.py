"""Versioned ERA5-Land input correction; never overwrites archived inputs/results.

The first stage audits replacement grid values and independently extracts all
basin means. No calibration is fitted. The later rebuild isolates this input
correction, retaining and explicitly flagging the legacy non-Volga limitations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from caspian_pipeline_config import BASINS, ATTRIBUTION_PERIODS
from docs.volga_validation.review_external_register import paired_metrics, annual_volume

OUT = ROOT / "output/era5_land_correction_20261025"
FIX = ROOT / "data/era5-land-fix-2022-2024"
START, END = pd.Timestamp("2022-09-01"), pd.Timestamp("2024-02-01")
VARIABLES = {"tp": ("p_{}_cm", 100), "e": ("e_{}_cm", 100),
             "sro": ("surface_runoff_{}_mm", 1000),
             "ssro": ("subsurface_runoff_{}_mm", 1000)}
FILES = {
    "volga": (ROOT / "data/volga-era5-land/data_stream-moda.nc",
              FIX / "era5_land_accum_byhour00_2022_2024_volga_area.nc"),
    "other": (ROOT / "data/era5-other-basins/era5_land_other_basins_1979_2025_monthly.nc",
              FIX / "era5_land_accum_byhour00_2022_2024_other_basins_area.nc"),
}
EXPECTED_FIX = {
    "volga": "5d5fd8c94566e3ef6a1bd32dddf7a4b81cfc7df29fc20cc8a0afccca4b2f97aa",
    "other": "9388fad0235860f86ba358837fdcccdf68d428d9a0b5164c082e85fc26cb9604",
}
INFLOWS = ("volga", "kura_aras", "ural", "terek", "sulak", "sefirdroor", "atrek", "emba")
COMPONENTS = {
    "storage_change": "caspian_storage_change_km3",
    "sea_pe": "pe_sea_km3",
    "river_inflow": "estimated_river_inflow_km3",
    "volga_inflow": "inflow_volga_km3_best",
    "nonvolga_inflow": "estimated_nonvolga_inflow_km3",
    "residual": "water_balance_residual_km3",
}
LIMITATION = "input_correction_only; legacy_nonvolga_targets_retained; not_validated_mouth_budget"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def monthly_axis(values):
    dates = pd.DatetimeIndex(values)
    months = dates.to_period("M").to_timestamp()
    if months.has_duplicates or not months.is_monotonic_increasing:
        raise ValueError("Duplicate or unsorted calendar months")
    return months


def affected(index):
    return (index >= START) & (index <= END)


def verify_frozen():
    manifest = json.loads((ROOT / "docs/volga_validation/frozen_inputs.json").read_text())
    for path, expected in manifest["sha256"].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Frozen input changed: {path}")
    return manifest


def load_pair(group):
    old_path, new_path = FILES[group]
    if sha(new_path) != EXPECTED_FIX[group]:
        raise ValueError("Replacement hash mismatch")
    with xr.open_dataset(old_path) as original, xr.open_dataset(new_path) as replacement:
        for coord in ("latitude", "longitude"):
            np.testing.assert_array_equal(original[coord].values, replacement[coord].values)
        if '"moda"' not in original.attrs.get("history", ""):
            raise ValueError("Original is not documented moda stream")
        if '"mnth"' not in replacement.attrs.get("history", ""):
            raise ValueError("Replacement is not documented mnth stream")
        t = monthly_axis(replacement.valid_time.values)
        pd.testing.assert_index_equal(t, pd.date_range("2022-01-01", "2024-12-01", freq="MS"))
        stamps = pd.DatetimeIndex(replacement.valid_time.values)
        if not ((stamps.hour == 0) & (stamps.day == 2)).all():
            raise ValueError("Unexpected monthly replacement timestamps")
        old = original[list(VARIABLES)].sel(valid_time=t).load()
        new = replacement[list(VARIABLES)].load().assign_coords(valid_time=t)
        for var in VARIABLES:
            expected_unit = "m of water equivalent" if var == "e" else "m"
            if old[var].attrs.get("units") != expected_unit or new[var].attrs.get("units") != expected_unit:
                raise ValueError(f"Unexpected units for {var}")
            if not np.array_equal(np.isnan(old[var]), np.isnan(new[var])):
                raise ValueError(f"Changed missing-data mask for {var}")
    return old, new


def basin_means(ds, basin):
    geo = gpd.read_file(basin.path).to_crs(4326).geometry.union_all()
    xx, yy = np.meshgrid(ds.longitude.values, ds.latitude.values)
    mask = shapely.contains_xy(geo, xx, yy)
    if not mask.any():
        raise ValueError(f"No grid cells for {basin.key}")
    w = xr.DataArray(np.cos(np.deg2rad(yy)) * mask,
                     dims=("latitude", "longitude"),
                     coords={"latitude": ds.latitude, "longitude": ds.longitude})
    t = monthly_axis(ds.valid_time.values)
    out = pd.DataFrame(index=t)
    for var, (template, scale) in VARIABLES.items():
        values = ds[var].weighted(w).mean(("latitude", "longitude")).values
        out[template.format(basin.key)] = values * t.days_in_month * scale
    out.index.name = "date"
    return out, int(mask.sum())


def audit():
    frozen = verify_frozen()
    master = pd.read_csv(ROOT / "output/caspian_master_monthly_dataset.csv", index_col=0, parse_dates=True)
    rows, basin_rows, old_parts, new_parts = [], [], [], []
    inputs = {str(p.relative_to(ROOT)): sha(p) for pair in FILES.values() for p in pair}
    supporting = [ROOT / p for p in (
        "caspian_pipeline_config.py", "data/era5-land-fix-2022-2024/request.json",
        "docs/volga_validation/frozen_inputs.json",
        "docs/volga_validation/review_external_register.py",
        "output/caspian_attribution_dataset.csv", "output/source_layers/basin_area_registry.csv",
        "output/methodology/component_uncertainty_propagation.csv",
        "output/volga_post2010_validation/professor_package_20261022/composite_annual.csv",
        "output/volga_post2010_validation/official_register_20261022/annual_comparison.csv",
        "prof_sent/ALL_DIGITIZED_CASPIAN_VOLGA_SERIES_CSV_PACKAGE.zip")]
    supporting.extend(ROOT / p for p in frozen["sha256"])
    for basin in BASINS:
        supporting.extend(basin.path.parent.glob(basin.path.stem+".*"))
    inputs.update({str(p.relative_to(ROOT)):sha(p) for p in supporting if p.is_file()})
    for group in FILES:
        old, new = load_pair(group)
        t = monthly_axis(new.valid_time.values)
        inside = affected(t)
        for v in VARIABLES:
            a, b = old[v].values, new[v].values
            identical = np.array_equal(a[~inside], b[~inside], equal_nan=True)
            if not identical:
                raise ValueError(f"Controls differ: {group}/{v}")
            rows.append({"area": group, "variable": v, "control_months": int((~inside).sum()),
                         "affected_months": int(inside.sum()), "control_grid_values_identical": identical,
                         "control_max_absolute_difference_m": float(np.nanmax(np.abs(a[~inside]-b[~inside]))),
                         "affected_max_absolute_difference_m": float(np.nanmax(np.abs(a[inside]-b[inside]))),
                         "missing_mask_identical": True})
        for basin in BASINS:
            if (basin.key == "volga") != (group == "volga"):
                continue
            a, n = basin_means(old, basin)
            b, _ = basin_means(new, basin)
            for var, (template, _) in VARIABLES.items():
                col = template.format(basin.key)
                err = (a[col] - master.loc[a.index, col]).abs().max()
                if not np.isfinite(err) or err > 5.01e-7:
                    raise ValueError(f"Original extraction does not reproduce master: {col}/{err}")
                basin_rows.append({"basin": basin.key, "variable": var, "grid_cells": n,
                                   "old_extraction_vs_master_max_abs_native_units": float(err),
                                   "control_basin_max_abs_native_units": float((a.loc[~inside,col]-b.loc[~inside,col]).abs().max()),
                                   "affected_old_over_corrected_median": float((a.loc[inside,col]/b.loc[inside,col]).median())})
            old_parts.append(a); new_parts.append(b)
        print(f"Audited {group}: all grid cells in 18 control months identical", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "grid_control_audit.csv", index=False)
    pd.DataFrame(basin_rows).to_csv(OUT / "basin_extraction_audit.csv", index=False)
    old_means = pd.concat(old_parts, axis=1)
    new_means = pd.concat(new_parts, axis=1)
    old_means.to_csv(OUT / "original_basin_means_2022_2024.csv", float_format="%.12g")
    new_means.to_csv(OUT / "corrected_basin_means_2022_2024.csv", float_format="%.12g")
    metadata = {"frozen_inputs": frozen, "input_sha256": inputs,
                "run_time_utc": datetime.now(timezone.utc).isoformat(),
                "python_version": sys.version,
                "package_versions": {name: version(name) for name in
                    ("numpy", "pandas", "xarray", "geopandas", "shapely", "scipy", "netCDF4", "PyMuPDF")},
                "window": [str(START.date()), str(END.date())],
                "variables": list(VARIABLES), "calibration_refitted": False,
                "basins": [b.key for b in BASINS],
                "official_notice": "https://forum.ecmwf.int/t/issue-affecting-era5-land-monthly-averaged-reanalysis-for-the-period-september-2022-to-february-2024/2370"}
    return master, old_means, new_means, metadata


def annual(s):
    """Calendar-complete totals, also valid for signed budget fluxes."""
    monthly_axis(s.index)
    if np.isinf(s.to_numpy(float)).any():
        raise ValueError("Infinite monthly values")
    return s.groupby(s.index.year).sum(min_count=12)


def epoch(s, start, end):
    values = s.reindex(range(start, end + 1))
    return float(values.mean()) if values.notna().all() else np.nan


def apply_correction(master, corrected_means, calibration, areas):
    """Apply fixed coefficients, never refit; mutate only the 18-month window."""
    out = master.copy()
    dates = pd.date_range(START, END, freq="MS")
    if not dates.isin(corrected_means.index).all():
        raise ValueError("Incomplete replacement window")
    if corrected_means.loc[dates].isna().any().any():
        raise ValueError("Missing corrected basin mean")
    changed = set(corrected_means.columns)
    out.loc[dates, corrected_means.columns] = corrected_means.loc[dates]
    for key, area in areas.items():
        p, e = out.loc[dates, f"p_{key}_cm"], out.loc[dates, f"e_{key}_cm"]
        updates = {f"pe_{key}_cm": p+e,
                   f"p_{key}_km3_proxy": p*area*1e-5,
                   f"e_{key}_km3_proxy": e*area*1e-5,
                   f"pe_{key}_km3_proxy": (p+e)*area*1e-5}
        runoff = out.loc[dates, f"surface_runoff_{key}_mm"] + out.loc[dates, f"subsurface_runoff_{key}_mm"]
        updates.update({f"runoff_{key}_mm": runoff, f"runoff_{key}_km3_proxy": runoff*area*1e-6})
        for col, value in updates.items():
            if col not in master:
                raise ValueError(f"Unexpected derived field: {col}")
            out.loc[dates, col] = value
            changed.add(col)
    coefficient_checks = []
    for row in calibration.itertuples():
        basin, proxy = row.basin, row.proxy_col
        predcol = f"inflow_{basin}_km3_calibrated_proxy"
        reproduced = (row.intercept + row.slope*master[proxy]).clip(lower=0)
        maximum_error = float((reproduced-master[predcol]).abs().max())
        if not np.isfinite(maximum_error) or maximum_error > 2e-6:
            raise ValueError(f"Frozen coefficients fail replay: {basin}/{maximum_error}")
        # Fixed calibration supplied by the archived full-precision metrics.
        out.loc[dates, predcol] = (row.intercept+row.slope*out.loc[dates,proxy]).clip(lower=0)
        changed.add(predcol)
        best = f"inflow_{basin}_km3_best"
        chosen = dates[out.loc[dates, f"inflow_{basin}_source"].eq("calibrated_proxy")]
        out.loc[chosen, best] = out.loc[chosen, predcol]
        changed.add(best)
        coefficient_checks.append({"basin": basin, "slope": row.slope, "intercept": row.intercept,
                                   "max_original_prediction_replay_error_km3_month": maximum_error,
                                   "refitted": False})
    for basin in ("atrek", "emba"):
        best = f"inflow_{basin}_km3_best"
        chosen = dates[out.loc[dates,f"inflow_{basin}_source"].eq("raw_proxy")]
        out.loc[chosen,best] = out.loc[chosen,f"runoff_{basin}_km3_proxy"]
        changed.add(best)
    bests = [f"inflow_{b}_km3_best" for b in INFLOWS]
    out.loc[dates, "estimated_river_inflow_km3"] = out.loc[dates,bests].sum(axis=1,min_count=8)
    out.loc[dates, "estimated_nonvolga_inflow_km3"] = out.loc[dates,bests[1:]].sum(axis=1,min_count=7)
    out.loc[dates, "estimated_balance_km3"] = out.loc[dates,"pe_sea_km3"] + out.loc[dates,"estimated_river_inflow_km3"]
    out.loc[dates, "water_balance_residual_km3"] = out.loc[dates,"caspian_storage_change_km3"] - out.loc[dates,"estimated_balance_km3"]
    changed.update(["estimated_river_inflow_km3", "estimated_nonvolga_inflow_km3",
                    "estimated_balance_km3", "water_balance_residual_km3"])
    pd.testing.assert_frame_equal(out.loc[~affected(out.index)], master.loc[~affected(master.index)])
    unchanged = [c for c in master if c not in changed]
    pd.testing.assert_frame_equal(out[unchanged], master[unchanged])
    pd.testing.assert_frame_equal(out.isna(), master.isna())
    # Imported rounding limits the original monthly identity to a few 1e-6 km3.
    np.testing.assert_allclose(out.water_balance_residual_km3,
                               out.caspian_storage_change_km3-out.pe_sea_km3-out.estimated_river_inflow_km3,
                               atol=2e-6, rtol=0, equal_nan=True)
    return out, sorted(changed), coefficient_checks


def period_tables(frame):
    rows = []
    periods = list(ATTRIBUTION_PERIODS) + [("2018-2024", "2018-01-01", "2024-12-01")]
    for label,start,end in periods:
        t = pd.date_range(start,end,freq="MS")
        sub = frame.reindex(t)
        row = {"period": label, "months": len(t), "status": LIMITATION}
        for name,col in COMPONENTS.items():
            row[name+"_km3_year"] = sub[col].sum(min_count=len(t))/(len(t)/12)
        for b in INFLOWS:
            row[f"{b}_km3_year"] = sub[f"inflow_{b}_km3_best"].sum(min_count=len(t))/(len(t)/12)
        rows.append(row)
    return pd.DataFrame(rows)


def table2_legacy_envelope(frame, calibration, original_table2):
    """Preserve the published assumption-based RSS model, not a verified CI.

    Storage/sea quantities and their old uncertainty assumptions are unchanged.
    Proxy RMSE is frozen. Only raw-flow-scaled uncertainty can change here.
    """
    periods = period_tables(frame).set_index("period")
    rmse = calibration.set_index("basin").rmse.to_dict()
    rows = []
    for original in original_table2.to_dict("records"):
        label = original["period"]
        y0,y1 = map(int,label.split("-"))
        sub = frame.loc[f"{y0}-01-01":f"{y1}-12-01"]
        variance = 0.
        for basin in INFLOWS:
            amount = periods.loc[label,f"{basin}_km3_year"]
            modes = sub[f"inflow_{basin}_source"].dropna().mode()
            if len(modes) != 1:
                raise ValueError("Ambiguous legacy source mode")
            mode = modes.iloc[0]
            sigma = (.5*abs(amount) if basin in ("atrek","emba") or mode=="raw_proxy"
                     else rmse[basin]*12 if mode=="calibrated_proxy" else .08*abs(amount))
            variance += sigma**2
        original["river_inflow_km3_year"] = periods.loc[label,"river_inflow_km3_year"]
        original["residual_km3_year"] = periods.loc[label,"residual_km3_year"]
        original["sigma_river_km3_year"] = math.sqrt(variance)
        original["sigma_residual_km3_year"] = math.sqrt(variance+original["sigma_storage_km3_year"]**2+original["sigma_pe_km3_year"]**2)
        original["residual_over_sigma"] = abs(original["residual_km3_year"])/original["sigma_residual_km3_year"]
        original["residual_within_1sigma"] = original["residual_over_sigma"] <= 1
        original["status"] = LIMITATION+"; legacy_assumption_RSS_not_confidence_interval"
        rows.append(original)
    return pd.DataFrame(rows)


def load_references():
    package = ROOT / "prof_sent/ALL_DIGITIZED_CASPIAN_VOLGA_SERIES_CSV_PACKAGE.zip"
    if sha(package) != "5f0fbb1c2181a85d79da3e8969adcab0ac30eae9200fcdb4ddba94007cc73be4":
        raise ValueError("Professor package changed")
    with zipfile.ZipFile(package) as z:
        long = pd.read_csv(z.open("Master_Annual_Long.csv"))
    if long.duplicated(["Year","Series_ID"]).any():
        raise ValueError("Duplicate literature year")
    wide = long.pivot(index="Year",columns="Series_ID",values="Value")
    composite = wide.VOLGA_Q_HR.copy()
    composite.loc[2022:2024] = wide.GKS25_Q.loc[2022:2024]
    composite = composite.loc[1993:2024]
    saved = pd.read_csv(ROOT / "output/volga_post2010_validation/professor_package_20261022/composite_annual.csv",index_col=0)
    np.testing.assert_allclose(composite, saved.professor_composite.reindex(composite.index),atol=1e-9,rtol=0)
    popov = pd.Series({y:annual_volume(q,y) for y,q in wide.POPOV_Q.dropna().items()})
    yearbook = pd.read_csv(ROOT / "output/volga_post2010_validation/official_register_20261022/annual_comparison.csv",index_col=0)
    return composite,popov,yearbook


def validation_outputs(old, new):
    composite,popov,yearbook = load_references()
    output = pd.DataFrame(index=pd.Index(range(1993,2026),name="year"))
    for name,frame in [("original_reconstruction_km3",old),("reconstruction_km3",new)]:
        output[name] = annual(frame.inflow_volga_km3_calibrated_proxy)
    output["observed_grdc_km3"] = annual(old.volga_discharge_km3_month)
    output["published_composite_km3"] = composite
    output["popov_pavlova_2025_km3"] = popov
    output["yearbook_tailwater_km3"] = yearbook.reference_km3_year
    output["yearbook_basis"] = yearbook.basis
    for col in ("source_conflict", "explicit_general_revision_note", "preliminary_edition_watermark", "source_pdf"):
        output["yearbook_"+col] = yearbook[col]
    output["composite_source"] = pd.Series({y:"Lahijani et al. 2023" if y<=2021 else "Ginzburg et al. 2025" for y in range(1993,2025)})
    output["composite_source_caveat"] = pd.Series({y:"literature_composite; not_independent_gauge_confirmation" for y in range(1993,2025)})
    output.loc[2024,"composite_source_caveat"] += "; Ginzburg_cites_meteojurnal; gauge_unspecified"
    output["reconstruction_m3s"] = [v/annual_volume(1,y) for y,v in output.reconstruction_km3.items()]
    output["input_correction_km3"] = output.reconstruction_km3-output.original_reconstruction_km3
    metrics = []
    references = {"professor_composite":composite.loc[2011:2024], "popov":popov.loc[2011:2024],
                  "yearbook_2011_2025_mixed_evidence":yearbook.reference_km3_year.loc[2011:2025]}
    for version,col in [("original","original_reconstruction_km3"),("corrected","reconstruction_km3")]:
        for label,obs in references.items():
            pred=output[col].reindex(obs.index)
            row=paired_metrics(obs,pred,label)
            row.update({"version":version,"nse":1-float(((pred-obs)**2).sum()/((obs-obs.mean())**2).sum())})
            metrics.append(row)
    changes=[]
    for name,s in {"original_continuous":output.original_reconstruction_km3,
                   "corrected_continuous":output.reconstruction_km3,
                   "professor_composite":composite,"popov":popov,
                   "original_budget_hybrid":annual(old.inflow_volga_km3_best),
                   "corrected_budget_hybrid":annual(new.inflow_volga_km3_best),
                   "yearbook_with_grdc_baseline":yearbook.reference_km3_year}.items():
        base = epoch(output.observed_grdc_km3 if name=="yearbook_with_grdc_baseline" else s,1993,2002)
        for a,b in [(2011,2017),(2018,2024),(2018,2025)]:
            recent=epoch(s,a,b)
            changes.append({"series":name,"recent_period":f"{a}-{b}","baseline_period":"1993-2002",
                            "baseline_mean_km3_year":base,"recent_mean_km3_year":recent,
                            "change_km3_year":recent-base,
                            "status":"complete_period" if np.isfinite(recent) else "unavailable_incomplete_period"})
    return output,pd.DataFrame(metrics),pd.DataFrame(changes)


def sampling_changes(frame):
    rows=[]
    columns={**COMPONENTS,"volga_continuous":"inflow_volga_km3_calibrated_proxy"}
    for name,col in columns.items():
        a=annual(frame[col]);base=a.reindex(range(1993,2003)).to_numpy(float)
        for last in (2024,2025):
            recent=a.reindex(range(2018,last+1)).to_numpy(float)
            if not np.isfinite(np.r_[base,recent]).all():
                raise ValueError("Incomplete comparison epoch")
            v0,v1=base.var(ddof=1)/len(base),recent.var(ddof=1)/len(recent)
            se=math.sqrt(v0+v1);df=(v0+v1)**2/(v0**2/(len(base)-1)+v1**2/(len(recent)-1))
            diff=recent.mean()-base.mean();half=stats.t.ppf(.975,df)*se
            rows.append({"component":name,"recent_period":f"2018-{last}","n_base":len(base),"n_recent":len(recent),
                         "difference_km3_year":diff,"se":se,"ci95_low":diff-half,"ci95_high":diff+half,
                         "p_value":2*stats.t.sf(abs(diff/se),df),"status":LIMITATION+"; iid_annual_sampling_only"})
    return pd.DataFrame(rows)


def rebuild(master, corrected_means, metadata):
    calpath = ROOT / "output/methodology/calibration_metrics_full.csv"
    calibration = pd.read_csv(calpath).merge(pd.read_csv(ROOT / "output/caspian_runoff_proxy_calibration.csv")[["basin","proxy_col"]],on="basin",validate="one_to_one")
    registry = pd.read_csv(ROOT / "output/source_layers/basin_area_registry.csv").set_index("basin").area_km2
    areas={}
    for basin in BASINS:
        area=float(gpd.read_file(basin.path).to_crs(6933).geometry.area.sum()/1e6)
        if abs(area-registry[basin.key]) > 5.01e-7:
            raise ValueError("Basin area mismatch")
        areas[basin.key]=area
    corrected, changed, replay = apply_correction(master,corrected_means,calibration,areas)
    bests=[f"inflow_{b}_km3_best" for b in INFLOWS]
    incomplete=corrected[bests].isna().any(axis=1) & corrected.estimated_river_inflow_km3.notna()
    # Do not silently repair unrelated months, but expose archived partial totals.
    incomplete_report=corrected.loc[incomplete,bests+["estimated_river_inflow_km3"]].copy()
    incomplete_report["status"]="legacy_partial_total_not_complete_inflow; unchanged_outside_correction_window"
    incomplete_report.to_csv(OUT / "incomplete_legacy_total_months.csv")
    if incomplete.loc["1993":"2025"].any():
        raise ValueError("A requested manuscript epoch contains partial legacy totals")
    target=OUT / "input_correction_only"
    target.mkdir(exist_ok=True)
    # A full master is exported, but its legacy target assumptions are NOT
    # reinstated in the current production pipeline or labelled validated.
    corrected.to_csv(target / "caspian_master_monthly_dataset.csv")
    attr_old=pd.read_csv(ROOT / "output/caspian_attribution_dataset.csv",index_col=0,parse_dates=True)
    attr=attr_old.copy()
    attr.loc[:,changed]=corrected.loc[attr.index,changed]
    attr.to_csv(target / "caspian_attribution_dataset.csv")
    for name in ("volga_era5_land_monthly.csv","other_basins_era5_land_monthly.csv"):
        source=ROOT / "data/era5" / name
        original=pd.read_csv(source,index_col=0,parse_dates=True)
        source_new=original.copy()
        columns=[c for c in corrected_means if c in original]
        dates=pd.date_range(START,END,freq="MS")
        source_new.loc[dates,columns]=corrected_means.loc[dates,columns]
        source_new.to_csv(target / name)
        metadata["input_sha256"][str(source.relative_to(ROOT))]=sha(source)
    t1=period_tables(corrected)
    t1.to_csv(target / "table1_period_budget.csv",index=False)
    old_t2=pd.read_csv(ROOT / "output/methodology/component_uncertainty_propagation.csv")
    check=table2_legacy_envelope(master,calibration,old_t2)
    for c in old_t2.select_dtypes(include="number"):
        np.testing.assert_allclose(check[c],old_t2[c],atol=1e-9,rtol=0)
    t2=table2_legacy_envelope(corrected,calibration,old_t2)
    t2.to_csv(target / "table2_legacy_uncertainty_envelope.csv",index=False)
    residual=corrected[["caspian_storage_change_km3","pe_sea_km3","estimated_river_inflow_km3","water_balance_residual_km3"]].copy()
    residual["original_residual_km3"]=master.water_balance_residual_km3
    residual["residual_correction_km3"]=residual.water_balance_residual_km3-residual.original_residual_km3
    residual["status"]=LIMITATION
    residual.to_csv(target / "residual_monthly.csv")
    fluxcols=list(dict.fromkeys(list(COMPONENTS.values())+[f"inflow_{b}_km3_best" for b in INFLOWS]+[c for c in changed if not c.endswith("source")]))
    annual(corrected[fluxcols]).to_csv(target / "annual_components.csv")
    sampling_changes(corrected).to_csv(target / "period_change_sampling_intervals.csv",index=False)
    pd.DataFrame(replay).to_csv(OUT / "frozen_coefficient_replay.csv",index=False)
    annual_volga,metrics,changes=validation_outputs(master,corrected)
    annual_volga.to_csv(OUT / "volga_annual_1993_2025.csv")
    metrics.to_csv(OUT / "volga_validation_metrics.csv",index=False)
    changes.to_csv(OUT / "volga_epoch_changes.csv",index=False)
    pd.DataFrame({"reconstruction_km3":corrected.inflow_volga_km3_calibrated_proxy,
                  "original_reconstruction_km3":master.inflow_volga_km3_calibrated_proxy,
                  "input_replaced":affected(corrected.index)}).loc["1993":"2025"].to_csv(OUT / "volga_monthly_1993_2025.csv")
    delta=t1.set_index("period").select_dtypes(include="number")-period_tables(master).set_index("period").select_dtypes(include="number")
    delta.to_csv(target / "budget_change_due_to_input_fix.csv")
    # Explicit publication gate, separate from numerical diagnostic completeness.
    pd.DataFrame([{"quantity":q,"status":"unverified_complete_mouth_budget","reason":"Sefidrud partial target; Ural station splice; Terek/Sulak headwater support; other reach/coverage uncertainty"}
                  for q in ("nonvolga_inflow","total_river_inflow","water_balance_residual")]).to_csv(OUT / "publication_readiness.csv",index=False)
    metadata.update({"changed_master_columns":changed,"all_other_master_values_unchanged":True,
                     "all_master_values_outside_window_unchanged":True,"missingness_unchanged":True,
                     "frozen_coefficient_source":str(calpath.relative_to(ROOT)),
                     "run_status":LIMITATION,"calibration_sha256":sha(calpath),
                     "no_new_main_volga_series_selected":True})
    metadata["legacy_partial_total_months_outside_study"]=[str(d.date()) for d in corrected.index[incomplete]]
    print(metrics[["comparison","version","pearson_r","bias_reconstruction_minus_reference_km3_year","rmse_km3_year","nse"]].to_string(index=False))
    print(changes.loc[changes.series.isin(["original_continuous","corrected_continuous"]),["series","recent_period","change_km3_year"]].to_string(index=False))
    print(t1.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    master, old, new, metadata = audit()
    if not args.audit_only:
        rebuild(master,new,metadata)
    verify_frozen()
    for path,digest in metadata["input_sha256"].items():
        if sha(ROOT / path) != digest:
            raise ValueError(f"Input mutated during run: {path}")
    metadata["script_sha256"]=sha(Path(__file__))
    metadata["output_sha256"]={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob("*.csv")}
    (OUT / "audit.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()

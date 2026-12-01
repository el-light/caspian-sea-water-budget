#!/usr/bin/env python3
"""Isolated, reproducible source-support and implementation audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import experiment_volga_alternatives as previous
import methodology_enhancements as methodology
from build_caspian_optimized_pipeline import (
    compose_grdc_calibration_targets, add_inflow_calibrations_and_balance,
)
from caspian_review_checks import ncep_polygon_monthly, pe_comparison, epoch_mean
from caspian_pipeline_config import GRDC_STATIONS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/remaining_methodology_review"


def csv(frame, name, index=False):
    frame.to_csv(OUT / name, index=index, float_format="%.12g")


def protected():
    hashes = previous.check_frozen()
    for directory in ("output/methodology", "output/volga_post2010_validation",
                      "output/volga_alternative_methodology", "output/volga_robustness_review"):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file():
                hashes[str(path.relative_to(ROOT))] = previous.sha256(path)
    for name in ("output/caspian_attribution_dataset.csv",
                 "output/source_layers/grdc_caspian_target_stations_monthly.csv",
                 "output/source_layers/grdc_caspian_target_station_metadata.csv",
                 "output/source_layers/basin_area_registry.csv"):
        hashes[name] = previous.sha256(ROOT / name)
    return hashes


def nonvolga_review(master):
    corrected_targets = compose_grdc_calibration_targets(master)
    corrected, fits = add_inflow_calibrations_and_balance(corrected_targets)
    csv(fits, "corrected_target_calibration.csv")
    a = master.grdc_sefirdrud_shahrud_looshan_km3_month
    b = master.grdc_sefirdrud_qezel_owzan_gilvan_km3_month
    monthly = pd.DataFrame({
        "shahrud_km3_month": a, "qezel_owzan_km3_month": b,
        "sefirdrud_original_target": master.grdc_sefirdrud_component_sum_km3_month,
        "sefirdrud_complete_target": corrected_targets.grdc_sefirdrud_component_sum_km3_month,
        "ural_kushum_km3_month": master.grdc_ural_kushum_km3_month,
        "ural_orenburg_km3_month": master.grdc_ural_orenburg_km3_month,
        "ural_original_target": master.grdc_ural_best_km3_month,
        "ural_fixed_station_target": corrected_targets.grdc_ural_best_km3_month,
        "ural_original_prediction": master.inflow_ural_km3_calibrated_proxy,
        "ural_fixed_station_prediction": corrected.inflow_ural_km3_calibrated_proxy,
        "sefirdrud_corrected_prediction": corrected.inflow_sefirdroor_km3_best,
        "corrected_full_river_inflow": corrected.estimated_river_inflow_km3,
        "corrected_full_residual": corrected.water_balance_residual_km3,
    })
    csv(monthly, "nonvolga_target_audit_monthly.csv", index=True)
    rows = []
    for label, column in (("original_spliced_ural", "ural_original_prediction"),
                          ("fixed_kushum_ural", "ural_fixed_station_prediction")):
        base, recent = epoch_mean(monthly[column], 1993, 2002), epoch_mean(monthly[column], 2018, 2025)
        rows.append({"case": label, "baseline_km3_year": base, "recent_km3_year": recent,
                     "change_km3_year": recent-base,
                     "scope": "calibrated gauge-scale proxy, NOT validated mouth inflow"})
    csv(pd.DataFrame(rows), "ural_target_sensitivity.csv")
    # Compare the actual primitive gauge fields, not the erroneous derived sums.
    metadata, checks = [], []
    areas = pd.read_csv(ROOT / "output/source_layers/basin_area_registry.csv").set_index("basin").area_km2
    basin_keys = {"volga_volgograd": "volga", "kura_aras_surra": "kura_araks",
                  "ural_kushum": "ural_with_region", "ural_orenburg": "ural_with_region",
                  "terek_vladikavkaz": "terek", "sulak_kazikumukhskoye_koysu": "sulak",
                  "sefirdrud_shahrud_looshan": "sefirdroor", "sefirdrud_qezel_owzan_gilvan": "sefirdroor"}
    path = ROOT / "data/discharge/grdc_caspian_rivers_monthly/grdc_large_region_monthly.nc"
    with xr.open_dataset(path) as ds:
        for spec in GRDC_STATIONS:
            gauge = ds.sel(id=spec.grdc_id)
            obs = gauge.runoff_mean.to_series().replace(-999., np.nan)
            obs.index = obs.index.to_period("M").to_timestamp()
            expected = (obs * obs.index.days_in_month * 86400 / 1e9).reindex(master.index)
            saved = master[f"grdc_{spec.key}_km3_month"]
            if not expected.isna().equals(saved.isna()):
                raise AssertionError(f"Native/prepared missingness differs: {spec.key}")
            error = float((expected-saved).abs().max())
            if error > 1e-6:
                raise AssertionError(f"Native/prepared conversion differs: {spec.key}: {error}")
            checks.append({"gauge": spec.key, "native_months_in_master": int(expected.notna().sum()),
                           "max_conversion_error_km3_month": error})
            area = float(gauge.area)
            metadata.append({"gauge": spec.key, "grdc_id": spec.grdc_id,
                             "native_station_name": str(gauge.station_name.item()),
                             "native_river_name": str(gauge.river_name.item()),
                             "native_catchment_km2": area, "predictor_polygon_km2": areas[basin_keys[spec.key]],
                             "gauge_area_over_predictor_area": area/areas[basin_keys[spec.key]],
                             "warning": "Area ratio is NOT a runoff fraction or a scaling correction"})
    csv(pd.DataFrame(metadata), "gauge_spatial_support.csv")
    csv(pd.DataFrame(checks), "native_grdc_conversion_checks.csv")
    overlap = master[["grdc_ural_kushum_km3_month", "grdc_ural_orenburg_km3_month"]].dropna()
    return {
        "sefirdrud_original_target_months": int(master.grdc_sefirdrud_component_sum_km3_month.notna().sum()),
        "sefirdrud_two_component_months": int((a.notna() & b.notna()).sum()),
        "sefirdrud_single_component_months": int((a.notna() ^ b.notna()).sum()),
        "ural_overlap_months": len(overlap),
        "ural_same_month_annualized_kushum": float(overlap.iloc[:, 0].mean()*12),
        "ural_same_month_annualized_orenburg": float(overlap.iloc[:, 1].mean()*12),
        "ural_overlap_orenburg_over_kushum": float(overlap.iloc[:, 1].sum()/overlap.iloc[:, 0].sum()),
        "full_corrected_river_valid_months": int(corrected.estimated_river_inflow_km3.notna().sum()),
        "volga_max_prediction_change": float((corrected.inflow_volga_km3_calibrated_proxy -
                                               master.inflow_volga_km3_calibrated_proxy).abs().max()),
        "ural_sensitivity": rows,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    before = protected()
    master = pd.read_csv(ROOT / "output/caspian_master_monthly_dataset.csv", parse_dates=["date"]).set_index("date")
    gauges = nonvolga_review(master)
    print("Verified native GRDC records and corrected target support", flush=True)
    ncep, cells, meta = ncep_polygon_monthly(ROOT)
    monthly, contrasts = pe_comparison(master, ncep)
    csv(monthly, "atmospheric_paired_monthly.csv", index=True)
    csv(contrasts, "atmospheric_epoch_changes.csv")
    csv(cells, "ncep_native_cell_support.csv")
    print("Computed matched-area atmospheric contrasts", flush=True)
    bootstraps = []
    for block in (12, 24, 36):
        result = methodology.volga_bootstrap_ci(block=block, output_path=OUT / f"volga_bootstrap_{block}months.csv")
        values = dict(zip(result.metric, result.value))
        bootstraps.append({"block_months": block, **{k: values[k] for k in
            ("delta_point_km3_yr", "combined_se", "ci95_low", "ci95_high", "p_value_combined",
             "valid_calendar_block_starts", "excluded_gap_crossing_starts")}})
        print(f"Calendar-safe {block}-month bootstrap completed", flush=True)
    csv(pd.DataFrame(bootstraps), "bootstrap_block_sensitivity.csv")
    lag = methodology.calibration_anomaly_validation(output_path=OUT / "calendar_safe_anomaly_diagnostics.csv")
    old_lag = pd.read_csv(ROOT / "output/methodology/calibration_anomaly_validation.csv")
    comparison = old_lag[["basin", "anom_best_lag", "anom_best_lag_r"]].merge(
        lag[["basin", "anom_best_lag", "anom_best_lag_r"]], on="basin", suffixes=("_old", "_calendar_safe"))
    csv(comparison, "lag_implementation_comparison.csv")
    # The lag comparison intentionally uses frozen old targets to isolate the
    # calendar correction; it must not be presented as validation of new targets.
    report(gauges, meta, contrasts, bootstraps)
    after = protected()
    if before != after:
        raise AssertionError("A protected file changed")
    inputs = ["data/discharge/grdc_caspian_rivers_monthly/grdc_large_region_monthly.nc",
              "data/ncep/prate.sfc.mon.mean.nc", "data/ncep/lhtfl.sfc.mon.mean.nc",
              "data/ncep/land.sfc.gauss.nc", "data/CaspianSea.gpkg"]
    code = ["review_remaining_methodology.py", "caspian_review_checks.py",
            "build_caspian_optimized_pipeline.py", "methodology_enhancements.py",
            "docs/remaining_methodology_review/PROTOCOL.md"]
    audit = {"protected_sha256": before, "input_sha256": {p: previous.sha256(ROOT/p) for p in inputs},
             "code_sha256": {p: previous.sha256(ROOT/p) for p in code},
             "gauge_review": gauges, "ncep_spatial_support": meta,
             "output_sha256": {p.name: previous.sha256(p) for p in sorted(OUT.iterdir())
                               if p.is_file() and p.name != "audit.json"}}
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print("Protected inputs/manuscripts/previous outputs unchanged", flush=True)


def report(gauges, meta, contrasts, bootstraps):
    def change(series, basis="dynamic_area"):
        return float(contrasts.loc[(contrasts.series == series) & (contrasts.area_basis == basis), "change_km3_year"].iloc[0])
    ural = gauges["ural_sensitivity"]
    lines = ["# Additional methodological review — 18 October 2026", "",
        "The original manuscript and results remain unchanged. These are separate corrected diagnostics, not a submission-ready replacement budget.", "",
        "## Confirmed non-Volga defects", "",
        f"- Sefidrud: {gauges['sefirdrud_single_component_months']} of {gauges['sefirdrud_original_target_months']} calibration-target months contain only one tributary. Only {gauges['sefirdrud_two_component_months']} months contain both. The old sum treated missing tributaries as zero. The corrected sum cannot support the existing 24-month minimum calibration, so its reconstructed discharge is unavailable.",
        f"- Ural: the target switched from Kushum to Orenburg. In their {gauges['ural_overlap_months']}-month common overlap, annualized means are {gauges['ural_same_month_annualized_kushum']:.2f} and {gauges['ural_same_month_annualized_orenburg']:.2f} km³/year. Orenburg is only {100*gauges['ural_overlap_orenburg_over_kushum']:.1f}% of Kushum over those SAME months. An unadjusted splice is not a single-station discharge record.",
        f"- The fixed-Kushum proxy changes by {ural[1]['change_km3_year']:.2f} km³/year between the paper's epochs, compared with {ural[0]['change_km3_year']:.2f} previously. Its recent mean is {ural[1]['recent_km3_year']:.2f}, versus {ural[0]['recent_km3_year']:.2f} km³/year. These are gauge-scale sensitivities, not a validated correction to mouth inflow. The fit now has only 120 months (1979–1988) and remains an extrapolation.",
        "- Failed discharge fits no longer silently fall back to raw runoff. Atrek/Emba retain their explicitly specified raw-proxy roles. A complete river total and residual are unavailable while Sefidrud is missing; no zero or fabricated component is inserted.",
        "- Terek and Sulak gauges cover about 3.5% and 3.8% of their predictor polygons. Area ratios are not discharge fractions. Their gauge-scale fits cannot establish whole-basin outlet fluxes, and no area-ratio correction is applied.", "",
        "Native GRDC monthly volumes and missingness match all eight primitive prepared station series within 1e-6 km³/month. The confirmed problem is target assembly/representativeness, not the m³/s-to-volume conversion. The Volga calibration method/window are unchanged; recomputing it from rounded prepared inputs changes saved monthly predictions by less than 1e-6 km³. No original Volga result is overwritten.", "",
        "## Atmospheric comparison corrected to matching area conventions", "",
        "Changes below are 2018–2025 minus 1993–2002, in km³/year. Both products use complete identical years and the same monthly GEBCO area (or the same fixed reference area).", "",
        "| Series | Dynamic area | Fixed 376,864 km² |", "|---|---:|---:|",
        f"| ERA5 | {change('era5_pe_cm'):+.2f} | {change('era5_pe_cm', 'fixed_area'):+.2f} |",
        f"| NCEP, full polygon | {change('polygon_pe_cm'):+.2f} | {change('polygon_pe_cm', 'fixed_area'):+.2f} |",
        f"| NCEP, native-water-cell sensitivity | {change('native_water_pe_cm'):+.2f} | {change('native_water_pe_cm', 'fixed_area'):+.2f} |", "",
        "The previous comparison mixed dynamic-area ERA5 with fixed-area NCEP and hard-coded the ERA5 contrast. Those implementation errors are corrected. The sign disagreement persists; it cannot be resolved by choosing the area convention.", "",
        f"NCEP has {meta['n_overlap_cells']} overlapping cells, of which {meta['n_native_water_cells']} are native water cells. {100*meta['native_land_overlap_fraction']:.1f}% of the polygon's intersection weight falls in native LAND cells. The full-polygon series is therefore a mixed model-surface diagnostic, not a clean independent lake evaporation estimate. The water-only alternative renormalizes a different spatial support and is a sensitivity, not proof of correctness. Constant latent heat also approximates ice-affected evaporation/sublimation.", "",
        "## Calendar gaps and uncertainty", "",
        "The old moving-block resampling removed missing rows before forming blocks, allowing the 1990/1992 boundary to be treated as adjacent months. Blocks now require consecutive calendar months. The point estimate/model and seed are unchanged. No block length is selected based on its interval.", "",
        "| Block (months) | Invalid old starts excluded | Conditional 95% interval (km³/year) |",
        "|---|---:|---:|"]
    for b in bootstraps:
        lines.append(f"| {b['block_months']} | {b['excluded_gap_crossing_starts']} | [{b['ci95_low']:.2f}, {b['ci95_high']:.2f}] |")
    lines += ["", "These retain the earlier approximate Welch-plus-bootstrap variance combination. They assume stationary calibration/residual behavior and independent annual sampling, and do not include input-product, routing, management, model-form, gauge-to-mouth, or non-Volga structural uncertainty. The numerical correction does not justify a fully validated attribution claim.", "",
        "Anomaly lag diagnostics now shift by calendar months, not rows after missing values are removed. Their old/new comparison intentionally retains the frozen old calibration targets to isolate the coding fix. These in-sample diagnostics must not be read as validation of the corrected non-Volga targets.", "",
        "## What can be concluded", "",
        "The observed Caspian decline is not overturned by these checks. But the total-inflow decomposition remains insufficiently supported: part of the non-Volga calibration is invalid, atmospheric products disagree, and the earlier ERA5/GLDAS Volga comparison remains unresolved. Do not claim that the project is free of methodological uncertainty or that the corrected complete water budget is available.", "",
        "For the professor's original request, keep the post-2010 Volga validation separate. A broader revision should replace heterogeneous/partial non-Volga targets with appropriate downstream observations or independently validated station-to-outlet models. Update manuscript claims only after deciding how these missing components will be represented.", "",
        "## Sources and reproducibility", "",
        "- [GRDC watershed definition](https://grdc.bafg.de/products/basin_layers/watershed_boundaries/): a station observation refers to its upstream catchment, not an arbitrary larger river polygon.",
        "- [GRDC data portal](https://grdc.bafg.de/data/data_portal/): station metadata/provenance. Exact station identifiers and areas used here are exported from the local GRDC NetCDF in gauge_spatial_support.csv.",
        "- [NOAA NCEP/NCAR R1 documentation](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html) and [NCEP variable units](https://www.cpc.ncep.noaa.gov/products/wesley/cdrom/table.ids.html). Native flux and land-mask files supply the reproducible monthly/cell evidence.",
        "- Fixed review rules: docs/remaining_methodology_review/PROTOCOL.md. Input/output hashes: audit.json. No files deleted and no original manuscript/results overwritten.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()

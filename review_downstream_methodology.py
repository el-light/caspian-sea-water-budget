#!/usr/bin/env python3
"""Isolated downstream accounting review; never rebuilds frozen publication files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import build_caspian_optimized_pipeline as pipeline
import analyze_caspian_component_drivers as drivers
import validate_water_balance_semantics as semantics
import review_remaining_methodology as previous
from caspian_budget_integrity import (
    INFLOW_COLUMNS, calendar_boundary_storage, fill_isolated_monthly_gaps,
    period_frame, strict_sum,
)
from caspian_pipeline_config import ATTRIBUTION_PERIODS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/downstream_methodology_review"
CODE = ("build_caspian_optimized_pipeline.py", "analyze_caspian_component_drivers.py",
        "validate_water_balance_semantics.py")


def protected():
    hashes = previous.protected()
    for directory in ("output/remaining_methodology_review",):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file():
                hashes[str(path.relative_to(ROOT))] = previous.previous.sha256(path)
    return hashes


def evidence(master):
    corrected, _ = pipeline.add_inflow_calibrations_and_balance(master)
    trimmed, _ = pipeline.drop_all_null_columns(corrected)
    curve = pd.read_csv(ROOT / "output/source_layers/gebco_caspian_hypsometry_curve.csv")
    qc = pipeline.build_qc_report(trimmed, curve)
    composition = drivers.build_inflow_source_composition(corrected)
    return {
        "code_sha256": {name: previous.previous.sha256(ROOT/name) for name in CODE},
        "period_components": semantics.period_components(corrected).to_dict("records"),
        "source_composition": composition.loc[composition.record_type.eq("aggregate")].to_dict("records"),
        "coverage_qc_after_null_pruning": qc.loc[qc.check.eq("inflow_basin_coverage_complete")].to_dict("records"),
        "sef_index_retained_after_null_pruning": "inflow_sefirdroor_km3_best" in trimmed.columns,
    }


def write_json(value, path):
    # Serialize unavailable results as JSON null, never the nonstandard NaN token.
    clean = json.loads(json.dumps(value, default=str), parse_constant=lambda _: None)
    path.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")


def csv(frame, name, index=False):
    frame.to_csv(OUT/name, index=index, float_format="%.12g")


def run_review(master):
    before = json.loads((OUT/"before_fix.json").read_text())
    if protected() != before["protected_sha256"]:
        raise AssertionError("Protected files changed since the pre-fix capture")
    corrected, fits = pipeline.add_inflow_calibrations_and_balance(master)
    trimmed, removed = pipeline.drop_all_null_columns(corrected)
    summary = drivers.build_period_component_summary(corrected)
    built = pipeline.build_period_attribution(corrected)
    validation = drivers.validate_components(corrected, summary, built)
    composition = drivers.build_inflow_source_composition(corrected)
    _, other_composition, _ = semantics.build_inflow_source_composition(corrected)
    pd.testing.assert_frame_equal(composition.loc[composition.record_type.eq("aggregate")].reset_index(drop=True),
                                  other_composition.reset_index(drop=True))
    try:
        drivers.validate_components(corrected, summary, pipeline.build_period_attribution(master))
    except RuntimeError as exc:
        historical_comparison = {"status": "correctly_rejected", "detail": str(exc)}
    else:
        raise AssertionError("Historical finite budget must not validate unavailable corrected totals")
    curve = pd.read_csv(ROOT/"output/source_layers/gebco_caspian_hypsometry_curve.csv")
    qc = pipeline.build_qc_report(trimmed, curve)
    columns = [*INFLOW_COLUMNS, *[c.replace("_km3_best", "_source") for c in INFLOW_COLUMNS],
               "caspian_storage_change_km3", "pe_sea_km3", "estimated_river_inflow_km3",
               "estimated_nonvolga_inflow_km3", "water_balance_residual_km3"]
    csv(corrected.reindex(columns=columns), "corrected_budget_monthly.csv", index=True)
    csv(summary, "corrected_component_period_summary.csv")
    csv(built, "corrected_period_attribution.csv")
    csv(semantics.period_components(corrected), "corrected_semantics_period_components.csv")
    csv(composition, "corrected_inflow_source_composition.csv")
    csv(validation, "component_validation.csv")
    csv(qc, "pipeline_qc.csv")
    csv(drivers.build_waterfall(summary), "corrected_accounting_deltas.csv")

    # Timing is a separate approximation, not an attempt to close missing fluxes.
    timing = calendar_boundary_storage(master.caspian_volume_km3)
    timing["original_storage_change_km3"] = master.caspian_storage_change_km3
    timing.index.name = "date"
    csv(timing, "storage_timing_monthly.csv", index=True)
    timing_rows = []
    for label, start, end in ATTRIBUTION_PERIODS:
        sub = period_frame(timing, start, end)
        years = len(sub)/12
        original = strict_sum(sub.original_storage_change_km3)/years
        sensitivity = strict_sum(sub.calendar_storage_sensitivity_km3)/years
        timing_rows.append({"period": label, "years": years,
                            "original_storage_km3_year": original,
                            "midpoint_boundary_sensitivity_km3_year": sensitivity,
                            "difference_km3_year": sensitivity-original})
    timing_periods = pd.DataFrame(timing_rows)
    csv(timing_periods, "storage_timing_periods.csv")
    timing_delta = {column: float(timing_periods.iloc[-1][column]-timing_periods.iloc[0][column])
                    for column in ("original_storage_km3_year", "midpoint_boundary_sensitivity_km3_year")}

    levels = pipeline.read_monthly_csv(ROOT/"data/altimetry/caspian_level_monthly.csv").caspian_level_cm
    raw = pd.read_csv(ROOT/"data/dahiti/dahiti.csv", parse_dates=["datetime"]).set_index("datetime")
    raw_monthly = (raw.wse.resample("MS").mean()*100).reindex(levels.index)
    raw_difference = float((raw_monthly-levels).abs().max())
    if not raw_monthly.isna().equals(levels.isna()) or raw_difference > .0001:
        raise AssertionError("Prepared altimetry no longer matches raw monthly means")
    old_fill = levels.interpolate(method="time", limit=1, limit_area="inside")
    new_fill = fill_isolated_monthly_gaps(levels)
    gap_audit = pd.DataFrame({"observed_level_cm": levels, "old_fill_cm": old_fill,
                              "isolated_gap_only_fill_cm": new_fill})
    csv(gap_audit, "altimetry_interpolation_audit.csv", index=True)
    gap_change = ~((old_fill.eq(new_fill)) | (old_fill.isna() & new_fill.isna()))

    areas = pd.read_csv(ROOT/"output/source_layers/basin_area_registry.csv").set_index("basin").area_km2.to_dict()
    derived = pipeline.derive_common_physical_features(master, 376864., areas)
    input_checks = []
    for key in areas:
        for family, components in (("runoff", [f"surface_runoff_{key}_mm", f"subsurface_runoff_{key}_mm"]),
                                    ("soil_index", [f"soil_moisture_{key}_l{i}" for i in (1, 2, 3, 4)])):
            if not set(components) & set(master.columns):
                continue
            out_col = f"runoff_{key}_mm" if family == "runoff" else f"soil_moisture_{key}_total"
            old = master.reindex(columns=components).sum(axis=1, min_count=1)
            new = derived[out_col]
            input_checks.append({"basin": key, "family": family, "required_components": len(components),
                                  "partial_component_months_rejected": int((old.notna() & new.isna()).sum()),
                                  "finite_value_max_difference": float((old-new).abs().max())})
    csv(pd.DataFrame(input_checks), "era5_component_completeness.csv")
    after = evidence(master)
    after.update({"historical_finite_vs_corrected_comparison": historical_comparison,
                  "storage_timing_epoch_changes": timing_delta,
                  "raw_monthly_altimetry_max_error_cm": raw_difference,
                  "altimetry_isolated_gaps_filled": [str(x.date()) for x in levels.index[levels.isna() & new_fill.notna()]],
                  "actual_altimetry_values_changed_from_old_fill": int(gap_change.sum()),
                  "era5_partial_component_months_rejected": sum(r["partial_component_months_rejected"] for r in input_checks),
                  "removed_nonbudget_null_column_count": len(removed),
                  "volga_max_change_from_frozen_rounding_km3_month": float((corrected.inflow_volga_km3_best-master.inflow_volga_km3_best).abs().max())})
    write_json(after, OUT/"after_fix.json")
    write_report(after, timing_rows)
    if protected() != before["protected_sha256"]:
        raise AssertionError("Protected artifacts changed during review")
    prior_audit = json.loads((ROOT/"output/remaining_methodology_review/audit.json").read_text())
    historical_code_changes = [name for name, expected in prior_audit["code_sha256"].items()
                               if previous.previous.sha256(ROOT/name) != expected]
    code_names = (*CODE, "caspian_budget_integrity.py", "review_downstream_methodology.py",
                  "verify_downstream_methodology.py", "tests/test_budget_integrity.py")
    inputs = ("data/altimetry/caspian_level_monthly.csv", "data/dahiti/dahiti.csv",
              "output/source_layers/gebco_caspian_hypsometry_curve.csv",
              "docs/downstream_methodology_review/PROTOCOL.md")
    audit = {"protected_sha256": before["protected_sha256"],
             "input_sha256": {name: previous.previous.sha256(ROOT/name) for name in inputs},
             "code_sha256": {name: previous.previous.sha256(ROOT/name) for name in code_names},
             "historical_code_version_changes": historical_code_changes,
             "output_sha256": {p.name: previous.previous.sha256(p) for p in sorted(OUT.iterdir())
                               if p.is_file() and p.name != "audit.json"}}
    write_json(audit, OUT/"audit.json")
    print(json.dumps({"storage_timing_epoch_changes": timing_delta,
                      "protected_files": len(before["protected_sha256"]),
                      "historical_code_version_changes": historical_code_changes,
                      "interpolation_changed_months": int(gap_change.sum())}, indent=2))


def write_report(after, timing_rows):
    changes = after["storage_timing_epoch_changes"]
    rows = ["# Downstream methodology review — 19 October 2026", "",
            "## Bottom line", "",
            "Several missing-data implementation errors are corrected. They do not supply the missing observations: a complete corrected river total, non-Volga total and residual remain unavailable. The observed accelerated lake-storage loss persists under the timing sensitivity tested here. This is not a certificate that all methodology or physical attribution is validated.", "",
            "## Confirmed errors and fixes", "",
            "- Actual pre-fix semantic summaries returned zero full inflow/non-Volga/residual for all four epochs even though those inputs were unavailable. Those totals now remain unavailable.",
            "- Source-composition tables labeled a seven-basin subtotal as a complete total and marked it `ok`. The subtotal is now explicitly `known_subtotal_km3`; full totals/fractions remain unavailable and status is `incomplete_inflow`.",
            "- All-null pruning removed Sefidrud, allowing QC to pass as `7/7`. Required budget columns are retained; QC now correctly fails as `7/8`. The missing 12.5% is a fraction of required basin-month slots, NOT 12.5% of river volume.",
            "- Missing comparisons could be skipped by validation. Matched unavailable totals are now `not_evaluable`; historical finite versus corrected unavailable totals are rejected. Missing periods, shortened denominators and duplicate months cannot establish completeness.",
            "- The storage-difference QC tolerance now accounts for rounding all three input terms to six CSV decimals (maximum 1.5e-6 km³ plus a small floating-point allowance). This prevents a rounding-only false alarm without changing storage values.",
            "- Full non-Volga plots require all seven basins; unavailable accounting deltas are not labeled as offsets. Five-year totals require all 60 calendar months. Annual summaries no longer duplicate the Volga column.",
            "- Native ERA5 runoff sums require both components; the legacy soil index requires all four layers. The soil index is still unweighted and must not be interpreted as water storage.",
            "- The isolated-gap interpolation policy is enforced explicitly. `limit=1` alone also fills part of a longer gap, as described in the [pandas API documentation](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.interpolate.html).", "",
            f"On the actual retained inputs, {after['actual_altimetry_values_changed_from_old_fill']} altimetry values differ from the old fill, and {after['era5_partial_component_months_rejected']} partial ERA5 component-month sums are rejected. These safeguards therefore do not manufacture a new current-data signal. The isolated filled month(s): {', '.join(after['altimetry_isolated_gaps_filled'])}.", "",
            "## Storage timing sensitivity", "",
            "The prepared levels match means of the raw DAHITI observations. Differencing volumes derived from those monthly-mean levels passes a telescoping identity but does not establish calendar-month endpoint alignment. Treating those derived volumes as midpoint states and interpolating to calendar boundaries is one explicit approximation, not an observed replacement or a closure correction. Volume at mean level also need not equal mean volume.", "",
            "| Period | Original dS (km³/year) | Midpoint-to-boundary sensitivity | Difference |",
            "|---|---:|---:|---:|"]
    for r in timing_rows:
        rows.append(f"| {r['period']} | {r['original_storage_km3_year']:.3f} | {r['midpoint_boundary_sensitivity_km3_year']:.3f} | {r['difference_km3_year']:+.3f} |")
    rows += ["", f"The 2018–2025 minus 1993–2002 storage-rate change is {changes['original_storage_km3_year']:.3f} km³/year originally and {changes['midpoint_boundary_sensitivity_km3_year']:.3f} km³/year under this sensitivity. Both indicate acceleration. No physical driver shares are recomputed from an incomplete budget.", "",
             "## Remaining limits", "",
             "The earlier station-support problems, insufficient complete Sefidrud overlap, post-2020 Volga observation gap and ERA5/NCEP atmospheric sign disagreement are not resolved by these software fixes. Existing bootstrap intervals are conditional diagnostics, not full structural-uncertainty intervals. Prior outputs/manuscript remain archived and should not be submitted as corrected full-budget results.", "",
             "## Reproducibility", "",
             "`before_fix.json` preserves reproduced failures and the pre-fix source/artifact fingerprints. `after_fix.json`, the exported CSVs and `audit.json` record the corrected checks. The protocol and verification notes are in `docs/downstream_methodology_review/`. The active pipeline is patched but the full publication pipeline was not run. Original manuscript/calibration/results and earlier review outputs were preserved; no files were deleted.", ""]
    (OUT/"REPORT.md").write_text("\n".join(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-before", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(ROOT/"output/caspian_master_monthly_dataset.csv", parse_dates=["date"]).set_index("date")
    if args.capture_before:
        path = OUT/"before_fix.json"
        if path.exists():
            raise FileExistsError("The pre-fix evidence is immutable; do not overwrite it")
        value = evidence(master)
        value["protected_sha256"] = protected()
        write_json(value, path)
        print("Captured pre-fix reproduction and preservation manifest")
    else:
        run_review(master)


if __name__ == "__main__":
    main()

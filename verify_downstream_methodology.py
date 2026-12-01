#!/usr/bin/env python3
"""Independent standard-library checks; no analysis-module imports."""
import calendar
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/downstream_methodology_review"
BASINS = ("volga", "kura_aras", "ural", "terek", "sulak", "sefirdroor", "atrek", "emba")
PERIODS = ((1993, 2002), (2003, 2010), (2011, 2017), (2018, 2025))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(s):
    return float(s) if s != "" else float("nan")


def near(a, b, tol=1e-7):
    a, b = float(a), float(b)
    if not math.isclose(a, b, rel_tol=0, abs_tol=tol):
        raise AssertionError((a, b, tol))


def maybe_near(a, b, tol=1e-7):
    a, b = number(a) if isinstance(a, str) else a, number(b) if isinstance(b, str) else b
    if math.isnan(a) and math.isnan(b):
        return
    near(a, b, tol)


def unique_months(rows):
    result = {r["date"]: r for r in rows}
    assert len(result) == len(rows), "Duplicate monthly keys"
    assert list(result) == sorted(result), "Unsorted monthly keys"
    return result


def complete_period(rows, first, last):
    by_date = unique_months(rows)
    return [by_date[f"{y:04d}-{m:02d}-01"] for y in range(first, last+1) for m in range(1, 13)]


def strict_total(values):
    return math.fsum(values) if values and all(math.isfinite(x) for x in values) else float("nan")


def main():
    audit = json.loads((OUT/"audit.json").read_text())
    before = json.loads((OUT/"before_fix.json").read_text())
    after = json.loads((OUT/"after_fix.json").read_text())
    assert audit["protected_sha256"] == before["protected_sha256"]
    for kind in ("protected_sha256", "input_sha256", "code_sha256"):
        for name, expected in audit[kind].items():
            assert sha(ROOT/name) == expected, ("Changed input/code/protected file", name)
    for name, expected in audit["output_sha256"].items():
        assert sha(OUT/name) == expected, ("Changed output", name)
    historical = json.loads((ROOT/"output/remaining_methodology_review/audit.json").read_text())
    changed = []
    for name, expected in historical["code_sha256"].items():
        if sha(ROOT/name) != expected:
            assert name in before["code_sha256"] and before["code_sha256"][name] == expected
            changed.append(name)
    assert sorted(changed) == sorted(audit["historical_code_version_changes"])
    for kind in ("protected_sha256", "input_sha256"):
        for name, expected in historical[kind].items():
            assert sha(ROOT/name) == expected, ("Changed historical artifact/input", name)
    for name, expected in historical["output_sha256"].items():
        assert sha(ROOT/"output/remaining_methodology_review"/name) == expected

    assert before["coverage_qc_after_null_pruning"][0]["status"] == "pass"
    assert before["coverage_qc_after_null_pruning"][0]["value"] == "min_basins=7/7"
    assert after["coverage_qc_after_null_pruning"][0]["status"] == "fail"
    assert after["coverage_qc_after_null_pruning"][0]["value"] == "min_basins=7/8"
    assert after["sef_index_retained_after_null_pruning"]
    assert after["historical_finite_vs_corrected_comparison"]["status"] == "correctly_rejected"
    monthly = read(OUT/"corrected_budget_monthly.csv")
    original = unique_months(read(ROOT/"output/caspian_master_monthly_dataset.csv"))
    prior_targets = unique_months(read(ROOT/"output/remaining_methodology_review/nonvolga_target_audit_monthly.csv"))
    composition = read(OUT/"corrected_inflow_source_composition.csv")
    semantics = {r["period"]: r for r in read(OUT/"corrected_semantics_period_components.csv")}
    for r in monthly:
        source = original[r["date"]]
        for c in ("inflow_volga_km3_best", "pe_sea_km3", "caspian_storage_change_km3"):
            maybe_near(r[c], source[c], 1e-6)
        maybe_near(r["inflow_ural_km3_best"], prior_targets[r["date"]]["ural_fixed_station_prediction"], 1e-7)
        assert r["inflow_sefirdroor_km3_best"] == ""
        for c in ("estimated_river_inflow_km3", "estimated_nonvolga_inflow_km3", "water_balance_residual_km3"):
            assert r[c] == "", ("Unknown full budget presented as finite", c, r["date"])
    for first, last in PERIODS:
        label = f"{first}-{last}"
        sub = complete_period(monthly, first, last)
        period_rows = [r for r in composition if r["period"] == label]
        assert len(period_rows) == 9
        for r in period_rows:
            basins = BASINS if r["record_type"] == "aggregate" else (r["basin"],)
            # Driver script uses polygon keys for two station targets.
            basins = tuple({"kura_araks": "kura_aras", "ural_with_region": "ural"}.get(b, b) for b in basins)
            values = [number(m[f"inflow_{b}_km3_best"]) for m in sub for b in basins]
            known = [v for v in values if math.isfinite(v)]
            maybe_near(r["total_inflow_km3"], strict_total(values), 2e-7)
            near(r["known_subtotal_km3"], math.fsum(known), 2e-7)
            near(r["missing_value_fraction"], (len(values)-len(known))/len(values), 1e-12)
            near(r["basin_month_slots"], len(values), 0)
            if len(known) < len(values):
                assert r["status"] == "incomplete_inflow" and r["observed_fraction"] == ""
        for out_col, in_col in (("storage_change_km3_year", "caspian_storage_change_km3"),
                                ("sea_pe_km3_year", "pe_sea_km3"), ("volga_inflow_km3_year", "inflow_volga_km3_best")):
            near(semantics[label][out_col], strict_total([number(r[in_col]) for r in sub])/(last-first+1))
        for c in ("river_inflow_km3_year", "nonvolga_inflow_km3_year", "residual_km3_year"):
            assert semantics[label][c] == ""
    validation = {r["check"]: r for r in read(OUT/"component_validation.csv")}
    for c in ("complete_budget_available", "period_summary_reproduces_builder"):
        assert validation[c]["status"] == "not_evaluable"
    for r in read(OUT/"corrected_accounting_deltas.csv"):
        if r["component"] in ("nonvolga_inflow", "residual"):
            assert r["delta_km3_year"] == "" and r["direction"] == "unavailable"

    timing = read(OUT/"storage_timing_monthly.csv")
    boundaries = {}
    for r in timing:
        date = dt.date.fromisoformat(r["date"])
        prev = (date-dt.timedelta(days=1)).replace(day=1)
        a = number(original.get(prev.isoformat(), {}).get("caspian_volume_km3", ""))
        b = number(original[r["date"]]["caspian_volume_km3"])
        w = calendar.monthrange(prev.year, prev.month)[1]
        z = calendar.monthrange(date.year, date.month)[1]
        boundary = a + (b-a)*w/(w+z)
        boundaries[r["date"]] = boundary
        maybe_near(r["midpoint_assumption_boundary_volume_km3"], boundary, 1e-6)
    for r in timing:
        date = dt.date.fromisoformat(r["date"])
        nxt = (date+dt.timedelta(days=32)).replace(day=1).isoformat()
        change = boundaries.get(nxt, float("nan"))-boundaries[r["date"]]
        maybe_near(r["calendar_storage_sensitivity_km3"], change, 1e-7)
    for r, (first, last) in zip(read(OUT/"storage_timing_periods.csv"), PERIODS):
        sub = complete_period(timing, first, last)
        years = last-first+1
        new = strict_total([number(x["calendar_storage_sensitivity_km3"]) for x in sub])/years
        old = strict_total([number(x["original_storage_change_km3"]) for x in sub])/years
        near(r["midpoint_boundary_sensitivity_km3_year"], new)
        near(r["original_storage_km3_year"], old)
        near(r["difference_km3_year"], new-old)
        near(new, (boundaries[f"{last+1}-01-01"]-boundaries[f"{first}-01-01"])/years)
    assert after["actual_altimetry_values_changed_from_old_fill"] == 0
    assert after["era5_partial_component_months_rejected"] == 0
    raw_months = {}
    for r in read(ROOT/"data/dahiti/dahiti.csv"):
        raw_months.setdefault(r["datetime"][:7]+"-01", []).append(float(r["wse"])*100)
    gap_rows = read(OUT/"altimetry_interpolation_audit.csv")
    for i, r in enumerate(gap_rows):
        values = raw_months.get(r["date"], [])
        mean = math.fsum(values)/len(values) if values else float("nan")
        maybe_near(r["observed_level_cm"], mean, .0001)
        value = number(r["observed_level_cm"])
        if not math.isfinite(value) and 0 < i < len(gap_rows)-1:
            left, right = gap_rows[i-1], gap_rows[i+1]
            t0, t1, t2 = map(dt.date.fromisoformat, (left["date"], r["date"], right["date"]))
            a, b = number(left["observed_level_cm"]), number(right["observed_level_cm"])
            value = a+(b-a)*(t1-t0).days/(t2-t0).days
        maybe_near(r["isolated_gap_only_fill_cm"], value, 1e-7)
        maybe_near(r["old_fill_cm"], value, 1e-7)
    print(f"Verified {len(monthly)} monthly records, all four accounting periods, 36 source-composition rows, "
          f"{len(timing)} storage-boundary cases, missing-data statuses, and protected/input/code/output hashes. "
          "Historical artifacts intact; historical source-code changes explicitly versioned.")


if __name__ == "__main__":
    main()

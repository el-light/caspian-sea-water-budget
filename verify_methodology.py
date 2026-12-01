#!/usr/bin/env python3
"""Unified read-only verification and fail-closed full-budget release check.

Default runs all regression tests and the three applicable independent
verifiers, then reports scientific limitations separately from software status.
--write-report writes only the new completion directory, never old results.
Exit 0: executed checks passed (NOT permission to claim full attribution).
--require-full-attribution additionally exits 2 while scientific gaps remain.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from caspian_observation_admission import file_sha256

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/methodology_completion_20261020"
VERIFIERS = ("verify_downstream_methodology.py", "verify_volga_alternatives.py",
             "verify_volga_robustness.py")
INPUTS = (
    "output/downstream_methodology_review/corrected_budget_monthly.csv",
    "output/downstream_methodology_review/storage_timing_periods.csv",
    "output/remaining_methodology_review/atmospheric_epoch_changes.csv",
    "output/remaining_methodology_review/gauge_spatial_support.csv",
    "output/volga_post2010_validation/validation_metrics.csv",
    "output/volga_alternative_methodology/epoch_changes.csv",
    "output/volga_robustness_review/product_epoch_changes.csv",
    "docs/methodology_completion_20261020/METHODS_REVISED.md",
    "docs/methodology_completion_20261020/DATA_REQUESTS.md",
    "docs/methodology_completion_20261020/SOURCE_REGISTER.md",
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def current_evidence(root=ROOT):
    """Evidence for THIS revision; no automatic scientific certification."""
    root = Path(root)
    rows = read_csv(root / INPUTS[0])
    indexed = {r["date"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate dates in corrected budget")
    expected_dates = [f"{year}-{month:02d}-01" for year in range(1993, 2026)
                      for month in range(1, 13)]
    missing_dates = [date for date in expected_dates if date not in indexed]
    required = [f"inflow_{basin}_km3_best" for basin in
                ("volga", "kura_aras", "ural", "terek", "sulak", "sefirdroor", "atrek", "emba")]
    from math import isfinite
    def finite(value):
        try:
            return isfinite(float(value))
        except (ValueError, TypeError):
            return False
    incomplete = {
        column: sum(not finite(indexed.get(date, {}).get(column)) for date in expected_dates)
        for column in required
    }
    total_missing = sum(not finite(indexed.get(date, {}).get("estimated_river_inflow_km3"))
                        for date in expected_dates)
    timing = read_csv(root / INPUTS[1])
    contrasts = {
        name: float(timing[-1][name]) - float(timing[0][name])
        for name in ("original_storage_km3_year", "midpoint_boundary_sensitivity_km3_year")
    }
    atmosphere = [r for r in read_csv(root / INPUTS[2]) if r["area_basis"] == "dynamic_area"]
    volga = read_csv(root / INPUTS[4])[0]
    alternative = read_csv(root / INPUTS[5])
    products = [r for r in read_csv(root / INPUTS[6]) if r["status"] == "complete_common_period"]
    # These are explicit unresolved scientific obligations, not inferred solely
    # from numerical completeness, a p-value, or whether products have one sign.
    blockers = [
        {"id": "post2010_original_gauge", "status": "unresolved",
         "reason": "2011–2020 comparison is digitized; no accepted original 2011–2025 "
                   "6977100 series with verified station/year/revision metadata."},
        {"id": "river_boundary_support", "status": "unresolved",
         "reason": "Headwater/tributary gauges are not sea-mouth fluxes. Downstream "
                   "routing, abstractions, delta losses and ungauged rivers remain unconstrained."},
        {"id": "remaining_boundary_terms", "status": "unresolved",
         "reason": "Kara-Bogaz-Gol transfer, net groundwater and direct lake withdrawals "
                   "have not been independently quantified or bounded."},
        {"id": "atmosphere_structural_uncertainty", "status": "unresolved",
         "reason": "Matched ERA5/NCEP changes disagree in sign; no independent evidence "
                   "yet justifies a unique atmospheric contribution/ranking."},
        {"id": "storage_time_and_geometry_uncertainty", "status": "unresolved",
         "reason": "Midpoint-to-boundary timing is a sensitivity, not observed endpoints; "
                   "full shoreline/hypsometry/datum covariance uncertainty is not propagated."},
        {"id": "attribution_uncertainty", "status": "unresolved",
         "reason": "Existing bootstrap intervals are conditional on model/inputs, not "
                   "joint structural and observation uncertainty for the complete budget."},
        {"id": "publication_revision", "status": "unresolved",
         "reason": "Original manuscript and packaged figures still contain superseded "
                   "full-budget results. They are preserved, not approved for submission."},
    ]
    if total_missing or any(incomplete.values()) or missing_dates:
        blockers.insert(0, {"id": "named_river_completeness", "status": "unavailable",
                           "reason": f"{total_missing}/396 full-inflow months unavailable; "
                                     "missing components cannot be zero-filled."})
    return {
        "scope": "2026-10-20 corrected diagnostic method; not full physical validation",
        "full_attribution_release": "blocked",
        "blockers": blockers,
        "calendar_months_required": len(expected_dates),
        "missing_calendar_rows": missing_dates,
        "missing_months_by_named_inflow": incomplete,
        "full_inflow_unavailable_months": total_missing,
        "storage_rate_epoch_change_km3_year": contrasts,
        "atmospheric_dynamic_area_epoch_changes": atmosphere,
        "provisional_volga_comparison": volga,
        "volga_alternative_epoch_changes": alternative,
        "volga_product_common_period_changes": products,
    }


def require_full_attribution():
    evidence = current_evidence()
    if evidence["full_attribution_release"] != "ready":
        ids = ", ".join(item["id"] for item in evidence["blockers"])
        raise RuntimeError(
            "Full-budget/publication rebuild refused before writing any result. "
            f"Unresolved: {ids}. Use verify_methodology.py for read-only checks; "
            "see docs/methodology_completion_20261020/METHODS_REVISED.md. "
            "This gate requires a new evidence-reviewed revision, not a bypass flag."
        )


def write_once(path, text):
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(f"Existing report differs; preserve it and version a new report: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(text)


def run_checks():
    env = {**os.environ, "MPLCONFIGDIR": "/private/tmp/caspian-volga-mpl"}
    commands = [[sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"]]
    commands += [[sys.executable, name] for name in VERIFIERS]
    results = []
    for command in commands:
        print("Checking:", " ".join(command[1:]), flush=True)
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        output = result.stdout + result.stderr
        print(output, end="" if output.endswith("\n") else "\n", flush=True)
        if result.returncode:
            raise RuntimeError(f"Verification failed: {command}")
        results.append({"command": command[1:], "status": "passed"})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--require-full-attribution", action="store_true")
    args = parser.parse_args()
    audit_path = ROOT / "output/downstream_methodology_review/audit.json"
    audit = json.loads(audit_path.read_text())
    protected = dict(audit["protected_sha256"])
    for directory in ("output/downstream_methodology_review",):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file():
                protected[str(path.relative_to(ROOT))] = file_sha256(path)
    # The independent verifiers check saved historical fingerprints as well.
    checks = run_checks()
    evidence = current_evidence()
    for name, expected in protected.items():
        if file_sha256(ROOT / name) != expected:
            raise AssertionError(f"Protected artifact changed: {name}")
    evidence["software_checks"] = checks
    evidence["protected_files_unchanged"] = len(protected)
    code = ("verify_methodology.py", "caspian_observation_admission.py",
            "reproduce_prepared_inputs.py", "tests/test_methodology_completion.py",
            "fetch_methodology_completion_sources.py")
    evidence["input_and_code_sha256"] = {
        name: file_sha256(ROOT / name) for name in (*INPUTS, *code)
    }
    if args.write_report:
        write_once(OUT / "STATUS.json", json.dumps(evidence, indent=2, allow_nan=False) + "\n")
        delta = evidence["storage_rate_epoch_change_km3_year"]
        text = (
            "# Unified methodology verification — 20 October 2026\n\n"
            "Software/regression and independent numerical checks passed. "
            "**Full physical attribution is NOT verified or release-ready.** "
            "Passing tests cannot supply missing observations or validate model physics.\n\n"
            f"{len(protected)} protected files unchanged. No files deleted. "
            "Original calibration, manuscript, datasets and earlier reviews preserved.\n\n"
            f"Required full-inflow months unavailable: {evidence['full_inflow_unavailable_months']}/396.\n\n"
            "Storage-rate change, 2018–2025 minus 1993–2002: "
            f"{delta['original_storage_km3_year']:.3f} km³/year (original timing), "
            f"{delta['midpoint_boundary_sensitivity_km3_year']:.3f} km³/year "
            "(midpoint-to-boundary sensitivity). Acceleration persists in this test; "
            "the driver shares do not follow from it.\n\n"
            "## Outstanding release requirements\n\n"
            + "\n".join(f"- **{b['id']}**: {b['reason']}" for b in evidence["blockers"])
            + "\n\n## Use and reproduce\n\n"
            "`python verify_methodology.py --write-report` runs tests and three independent "
            "verifiers without rebuilding old outputs. `--require-full-attribution` exits "
            "2 after successful software checks while the scientific release is blocked. "
            "The legacy publication rebuild now refuses before its first write. "
            "These checks do not enforce access controls on manually invoked scripts.\n\n"
            "The consolidated method, data requests, and source-status register are in "
            "`docs/methodology_completion_20261020/`. `STATUS.json` records evidence, "
            "file hashes and separate software/scientific statuses. The old remaining-review "
            "code fingerprint is superseded explicitly by the downstream audit, not silently refreshed.\n"
        )
        write_once(OUT / "REPORT.md", text)
    print(json.dumps({key: evidence[key] for key in
                      ("full_attribution_release", "full_inflow_unavailable_months",
                       "storage_rate_epoch_change_km3_year", "protected_files_unchanged")}, indent=2))
    if args.require_full_attribution:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

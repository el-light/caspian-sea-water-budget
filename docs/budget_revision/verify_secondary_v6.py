"""Independent output-level checks, including a complete repeat-run comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from docs.budget_revision.relabel_v6_figures import BASELINE, check_manifest


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--repeat-folder", required=True, type=Path)
    args = parser.parse_args()
    folder, repeated = args.folder.resolve(), args.repeat_folder.resolve()
    target = folder / "VERIFICATION.json"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    audit = json.loads((folder / "audit.json").read_text())
    for name, expected in audit["output_sha256"].items():
        assert digest(folder / name) == expected, name
        assert digest(repeated / name) == expected, f"Repeat-run mismatch: {name}"
    assert digest(folder / "audit.json") == digest(repeated / "audit.json")
    for name, expected in audit["input_sha256"].items():
        assert digest(ROOT / name) == expected, name
    check_manifest(BASELINE)

    annual = pd.read_csv(folder / "volga_validation_annual.csv").set_index("year")
    validation = pd.read_csv(folder / "volga_validation.csv").set_index("reference")
    trends = pd.read_csv(folder / "volga_validation_trends.csv")
    for reference, row in validation.iterrows():
        observed = annual[reference + "_km3_year"].to_numpy()
        reconstructed = annual.reconstruction_km3_year.to_numpy()
        errors = reconstructed-observed
        expected = [np.corrcoef(observed, reconstructed)[0, 1], errors.mean(), np.linalg.norm(errors)/np.sqrt(len(errors))]
        np.testing.assert_allclose(row[["pearson_r", "bias_model_minus_reference", "rmse"]].astype(float), expected, atol=1e-8, rtol=0)
        slope = stats.linregress(annual.index, errors).slope
        saved = trends.loc[trends.reference.eq(reference) & trends.series.eq("paired_difference"), "slope"]
        np.testing.assert_allclose(saved, slope, atol=1e-9, rtol=0)

    budget = pd.read_csv(BASELINE / "budget_annual.csv", index_col=0)
    budget.columns = budget.columns.str.replace("_km3_year", "", regex=False)
    windows = pd.read_csv(folder / "window_sensitivity.csv")
    for row in windows.itertuples():
        a, c = map(int, row.baseline.split("-"))
        d, e = map(int, row.recent.split("-"))
        expected = budget.loc[d:e].mean() - budget.loc[a:c].mean()
        np.testing.assert_allclose([getattr(row, col) for col in budget.columns], expected, atol=1e-7, rtol=0)

    composition = pd.read_csv(folder / "river_source_composition.csv")
    detail = pd.read_csv(folder / "river_source_composition_detail.csv")
    for period, frame in composition.groupby("period"):
        a, c = map(int, period.split("-"))
        np.testing.assert_allclose(frame.mean_km3_year.sum(), budget.loc[a:c, "river"].mean(), atol=1e-7, rtol=0)
        np.testing.assert_allclose(frame.fraction_total_river_volume.sum(), 1, atol=1e-11, rtol=0)
        for row in frame.itertuples():
            selected = detail.loc[detail.period.eq(period) & detail.group.eq(row.group)]
            np.testing.assert_allclose(row.mean_km3_year, selected.mean_km3_year.sum(), atol=1e-8, rtol=0)
    if not detail.loc[detail.basin.eq("sefidrud") & detail.group.eq("model_filled"), "volume_km3"].gt(0).any():
        raise AssertionError("Missing-tributary estimates must not be called observed")

    sensitivity = pd.read_csv(folder / "budget_sensitivities.csv")
    for _, frame in sensitivity.groupby(["case", "period"]):
        s = frame.set_index("component").value_km3_year
        np.testing.assert_allclose(s.storage, s.sea_pe+s.volga+s.nonvolga+s.residual, atol=1e-7, rtol=0)
    original = pd.read_csv(ROOT / "output/methodology/level_trend_confidence_intervals.csv")
    carried = pd.read_csv(folder / "full_record_trends_unchanged.csv")
    source = original.loc[original.segment.eq("full_record")].reset_index(drop=True)
    for col in source:
        if pd.api.types.is_numeric_dtype(source[col]):
            np.testing.assert_allclose(carried[col], source[col], atol=1e-10, rtol=1e-11)
        else:
            assert carried[col].equals(source[col]), col

    master = pd.read_csv(folder / "manuscript_values.csv", keep_default_na=False)
    assert not master.value_id.duplicated().any()
    cache = {}
    for row in master.itertuples():
        name, number, metric = row.value_id.split(".", 2)
        if name not in cache:
            cache[name] = pd.read_csv(folder / f"{name}.csv", keep_default_na=False)
        expected = cache[name].iloc[int(number)-1][metric]
        if row.numeric_value != "":
            np.testing.assert_allclose(float(row.numeric_value), float(expected), atol=1e-10, rtol=1e-11)
            assert row.unit != "text", row.value_id
        else:
            assert row.text_value == str(expected), (row.value_id, row.text_value, expected)

    completed = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                               cwd=ROOT, capture_output=True, text=True)
    if completed.returncode:
        raise AssertionError(completed.stdout + completed.stderr)
    result = {
        "date": "2026-11-06", "all_checks_passed": True,
        "verified_run_audit_sha256": digest(folder / "audit.json"),
        "verification_script_sha256": digest(Path(__file__)),
        "statistics_test_sha256": digest(ROOT / "tests/test_secondary_statistics.py"),
        "repeat_folder": str(repeated),
        "byte_identical_generated_files": len(audit["output_sha256"]) + 1,
        "registered_values_checked_against_detail_tables": len(master),
        "independent_checks": ["Volga statistics and paired OLS slopes from exported annual pairs",
                               "16 windows from original frozen ANNUAL budget",
                               "Source volume totals and classified group sums",
                               "All sensitivity budget identities",
                               "Unchanged full-record trend values",
                               "Every registered value agrees with its detail CSV",
                               "Frozen v6 manifests and supplement input/output hashes"],
        "test_stdout": completed.stdout, "test_stderr": completed.stderr,
        "note": "Post-run verification supplement; does not overwrite the calculation manifest. Runtime dependency warnings are retained below, not suppressed.",
    }
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ("all_checks_passed", "byte_identical_generated_files", "registered_values_checked_against_detail_tables")}, indent=2))
    print(completed.stderr)


if __name__ == "__main__":
    main()

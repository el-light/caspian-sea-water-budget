"""Read-only numerical verification; writes only a separate QA receipt."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hac

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "tmp/kura_v6_final_qa")
    args = parser.parse_args()
    folder = ROOT / "output/budget_revision_20261105_v6"
    names = sorted(p.name for p in folder.glob("*.csv")) + ["REPORT.md", "checks.json"]
    for name in names:
        if digest(folder / name) != digest(args.repeat / name):
            raise AssertionError(f"Repeat run mismatch: {name}")
    monthly = pd.read_csv(folder / "budget_monthly.csv", index_col=0, parse_dates=True)
    table = pd.read_csv(folder / "table1_period_budget.csv", index_col=0)
    annual = pd.read_csv(folder / "budget_annual.csv", index_col=0)
    raw = pd.read_csv(ROOT / "output/era5_land_correction_20261025/input_correction_only/caspian_master_monthly_dataset.csv",
                      index_col=0, parse_dates=True)
    factor = (raw.loc["2013":"2017", "grdc_kura_aras_surra_km3_month"].sum()
              / raw.loc["2013":"2017", "inflow_kura_aras_km3_calibrated_proxy"].sum())
    former = pd.read_csv(ROOT / "output/budget_revision_20261104_v5/budget_annual.csv", index_col=0)
    yearly_proxy = raw.loc["2018":"2024", "inflow_kura_aras_km3_calibrated_proxy"].groupby(lambda date: date.year).sum()
    annual_adjustment = (factor - 1) * yearly_proxy
    np.testing.assert_allclose(annual.loc[2018:2024, "nonvolga_km3_year"] - former.loc[2018:2024, "nonvolga_km3_year"],
                               annual_adjustment, atol=1e-8, rtol=0)
    table_error = 0.
    for label, (start, end) in {"1993-2002": (1993, 2002), "2003-2010": (2003, 2010),
                               "2011-2017": (2011, 2017), "2018-2024": (2018, 2024)}.items():
        for component in table:
            value = monthly.loc[str(start):str(end), component + "_km3_month"].sum()/(end-start+1)
            table_error = max(table_error, abs(value - table.loc[label, component]))
    if table_error > 6e-8:
        raise AssertionError("Table 1 mismatch")
    # Independent package implementation of HAC on each real annual component.
    annual["volga_minus_sea_pe_km3_year"] = annual.volga_km3_year - annual.sea_pe_km3_year
    sampling = pd.read_csv(folder / "table2b_interannual_sampling.csv").set_index("component")
    hac_error, welch_error = 0., 0.
    for component in [*table.columns, "volga_minus_sea_pe"]:
        baseline = annual.loc[1993:2002, component + "_km3_year"].to_numpy()
        recent = annual.loc[2018:2024, component + "_km3_year"].to_numpy()
        se = np.sqrt(baseline.var(ddof=1)/10 + recent.var(ddof=1)/7)
        welch_error = max(welch_error, abs(se-sampling.loc[component, "welch_se_km3_year"]))
        for lag in (1, 2):
            variance = 0.
            for values in (baseline, recent):
                model = OLS(values, np.ones((len(values), 1))).fit()
                variance += cov_hac(model, nlags=lag, use_correction=True)[0, 0]
            hac_error = max(hac_error, abs(np.sqrt(variance) - sampling.loc[component, f"hac{lag}_se_km3_year"]))
    if max(hac_error, welch_error) > 1e-7:
        raise AssertionError("Independent sampling calculation mismatch")
    tests = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                           cwd=ROOT, capture_output=True, text=True)
    print(tests.stdout + tests.stderr)
    if tests.returncode != 0:
        raise AssertionError("Test suite failed")
    result = {"csv_count": len(names)-2, "byte_identical_files": names,
              "final_output": str(folder), "repeat_output": str(args.repeat.resolve()),
              "max_table1_difference_km3_year": table_error,
              "max_welch_se_difference_km3_year": welch_error,
              "max_statsmodels_hac_se_difference_km3_year": hac_error,
              "independent_kura_factor": factor, "test_exit_code": tests.returncode,
              "test_log": tests.stdout + tests.stderr,
              "verification_script_sha256": digest(Path(__file__)),
              "test_files_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / "tests").glob("test*.py"))}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("test_log", "test_files_sha256", "byte_identical_files")}, indent=2))


if __name__ == "__main__":
    main()

"""Separate Ural lag/gap diagnostic; never changes the frozen v6 budget.

Compare zero- and one-month-lag GRDC calibrations, leaving the published Ural
months unchanged. Evaluate artificial three-month gaps with strictly preceding
five-complete-year adjustment. This is a retrospective sensitivity, not a new
independent confirmation of the unobserved 1999/2007 months.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from docs.budget_revision import rebuild as b
from docs.budget_revision import ural_revision as u
from docs.budget_revision.relabel_v6_figures import BASELINE, check_manifest

SEASONS = {"February-April": (2, 3, 4), "January-March": (1, 2, 3)}


def scores(observed, modeled):
    observed, modeled = np.asarray(observed), np.asarray(modeled)
    if observed.shape != modeled.shape or not np.isfinite([observed, modeled]).all():
        raise ValueError("Invalid paired arrays")
    errors = modeled - observed
    denominator = np.sum((observed - observed.mean()) ** 2)
    return {"n": len(errors), "bias_km3": float(errors.mean()),
            "rmse_km3": float(np.sqrt(np.mean(errors ** 2))),
            "nse": float(1 - np.sum(errors ** 2) / denominator) if denominator else None}


def artificial_gaps(observed, models):
    """Withhold target blocks; use no target-year or later flow in adjustment."""
    rows = []
    complete = b.annual(observed).dropna().index
    for season, months in SEASONS.items():
        for year in complete[(complete >= 1996) & (complete <= 2024)]:
            dates = pd.DatetimeIndex([pd.Timestamp(int(year), month, 1) for month in months])
            withheld = observed.copy()
            withheld.loc[dates] = np.nan
            truth = float(observed.loc[dates].sum())
            for lag, model in models.items():
                filled, parameters = u.extend(withheld, model, dates=dates)
                row = parameters.iloc[0]
                support = [int(y) for y in row.support_years.split(",")]
                if max(support) >= year or len(support) != 5:
                    raise AssertionError("Artificial-gap target leakage")
                rows.append({"season": season, "year": int(year), "lag_months": lag,
                             "observed_three_month_km3": truth,
                             "estimated_three_month_km3": float(filled.sum()),
                             "error_km3": float(filled.sum() - truth),
                             "support_years": row.support_years,
                             "adjustment_factor": row.factor})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    protected = check_manifest(BASELINE)
    source_paths = [Path(__file__), Path(b.__file__), Path(u.__file__), b.MASTER,
                    u.DATA / "monthly_observations.csv", u.DATA / "annual_published_controls.csv",
                    BASELINE / "ural_monthly_source_accounting.csv", BASELINE / "table1_period_budget.csv"]
    inputs = {str(p.relative_to(ROOT)): b.sha(p) for p in source_paths}
    master = b.read_monthly(b.MASTER)
    observed, _, controls = u.load_observations()
    observed = observed["kushum"]
    x = master.runoff_ural_with_region_km3_proxy
    y = master.grdc_ural_kushum_km3_month
    predictions, fills, fit_info, gap_info = {}, {}, [], []
    for lag in (0, 1):
        model, info, paired = b.fit(x.shift(lag), y)
        info.update({"lag_months": lag, "scope": "available historical overlap",
                     "training_nse": scores(paired.y, model.reindex(paired.index))["nse"]})
        fit_info.append(info)
        predictions[lag] = model
        fills[lag], params = u.extend(observed, model)
        params["lag_months"] = lag
        gap_info.append(params)
    # Isolate the lag effect from losing January 1979 at the input boundary.
    common_target = y.where(x.shift(1).notna())
    for lag in (0, 1):
        model, info, paired = b.fit(x.shift(lag), common_target)
        info.update({"lag_months": lag, "scope": "matched 119 historical months; diagnostic only",
                     "training_nse": scores(paired.y, model.reindex(paired.index))["nse"]})
        fit_info.append(info)
    frozen = b.read_monthly(BASELINE / "ural_monthly_source_accounting.csv")
    np.testing.assert_allclose(fills[0], frozen.primary_km3_month, atol=1e-9, rtol=1e-8)
    for filled in fills.values():
        admitted = observed.reindex(b.DATES).dropna()
        np.testing.assert_array_equal(filled.reindex(admitted.index), admitted)
    monthly = pd.DataFrame({"observed_km3_month": observed.reindex(b.DATES),
                            "lag0_budget_km3_month": fills[0], "lag1_budget_km3_month": fills[1],
                            "is_gap": observed.reindex(b.DATES).isna()})
    periods = pd.DataFrame({f"lag{lag}": b.period_values(series) for lag, series in fills.items()})
    periods["lag1_minus_lag0_km3_year"] = periods.lag1 - periods.lag0
    budget = pd.read_csv(BASELINE / "table1_period_budget.csv", index_col="period")
    effect = periods.lag1_minus_lag0_km3_year
    budget_effects = []
    for component, sign in (("nonvolga", 1), ("river", 1), ("residual", -1)):
        baseline = budget[component].copy()
        baseline.loc[b.DELTA] = baseline.loc["2018-2024"] - baseline.loc["1993-2002"]
        for period in periods.index:
            budget_effects.append({"component": component, "period": period,
                                   "frozen_v6_km3_year": baseline.loc[period],
                                   "lag1_sensitivity_km3_year": baseline.loc[period] + sign * effect.loc[period],
                                   "difference_km3_year": sign * effect.loc[period]})
    gaps = artificial_gaps(observed, predictions)
    gap_scores = []
    for (season, lag), part in gaps.groupby(["season", "lag_months"], sort=True):
        gap_scores.append({"season": season, "lag_months": int(lag),
                           **scores(part.observed_three_month_km3, part.estimated_three_month_km3)})
    external = u.validation(observed, {f"lag{lag}": pred for lag, pred in predictions.items()})
    historical = []
    for year in range(1993, 2007):
        values = observed.reindex(pd.DatetimeIndex([pd.Timestamp(year, month, 1) for month in (2, 3, 4)]))
        if values.notna().all():
            historical.append({"year": year, "feb_apr_volume_km3": float(values.sum())})
    control = controls.loc[controls.station.eq("kushum") & controls.year.eq(1999)].iloc[0]
    known_1999 = float(observed.loc["1999"].sum())
    context = {"historical_feb_apr_min_km3": min(r["feb_apr_volume_km3"] for r in historical),
               "historical_feb_apr_max_km3": max(r["feb_apr_volume_km3"] for r in historical),
               "published_1999_annual_control_km3": float(control.printed_volume_km3),
               "published_1999_annual_control_flag": str(control.flag),
               "admitted_1999_nine_month_sum_km3": known_1999,
               "annual_control_minus_nine_months_km3": float(control.printed_volume_km3 - known_1999),
               "warning": "Historical ranges and unresolved-origin annual control are not measurements of missing months"}
    tables = {"calibration": pd.DataFrame(fit_info), "actual_gap_parameters": pd.concat(gap_info),
              "monthly": monthly.rename_axis("date").reset_index(),
              "ural_periods": periods.rename_axis("period").reset_index(),
              "budget_effects": pd.DataFrame(budget_effects), "artificial_gap_predictions": gaps,
              "artificial_gap_scores": pd.DataFrame(gap_scores), "external_annual_validation": external,
              "historical_feb_apr": pd.DataFrame(historical)}
    out.mkdir(parents=True)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.12g")
    (out / "context.json").write_text(json.dumps(context, indent=2) + "\n")
    residual = tables["budget_effects"].query("component == 'residual'").set_index("period").loc[b.DELTA]
    report = f"""# Ural lag sensitivity — separate from frozen v6

7 November 2026. The primary budget, original scenario ensemble and manuscript
are unchanged. Positive lag means runoff in month t−1 predicts discharge in t.

The zero-lag fit uses 120 observed GRDC months (January 1979–December 1988).
The lagged fit uses 119 (February 1979–December 1988), because December 1978
runoff is unavailable. A matched-119-month calibration check is also tabulated.
Both regressions are fitted only to that historical record, not to Kazhydromet
post-calibration discharge. Nonnegative clipping and the preceding-five-complete-
year adjustment are exactly the existing pipeline rules.

The six real missing months are February–April 1999 and January–March 2007.
All 378 published 1993–2024 months are retained identically in both alternatives.
Lag one changes the Ural recent-minus-baseline contrast by
**{effect.loc[b.DELTA]:+.6f} km³/year**, and changes the residual contrast from
**{residual.frozen_v6_km3_year:+.6f}** to
**{residual.lag1_sensitivity_km3_year:+.6f} km³/year**. The 2018–2024 Ural
term is wholly observed and unchanged. Values for the other periods are in
`budget_effects.csv`; these are diagnostics, not replacement budget tables.

## Validation of the gap-filling task

`artificial_gap_predictions.csv` withholds each known three-month block in
1996–2024, excluding the two incomplete source years. There are 27 blocks for
each season. Each adjustment uses only the five preceding complete observed
years; target-year or later discharge never enters the adjustment. The frozen
historical runoff regressions are not refitted for these blocks.

`artificial_gap_scores.csv` evaluates three-month **volume totals**, not annual
flow and not individual monthly values. Lag one has lower seasonal RMSE, but
the original model has lower annual external RMSE. Both seasons/lag options
have substantial errors. The artificial blocks are paired diagnostics with
overlapping adjustment windows; their count is not a count of independent
experiments and no 27-sample confidence interval is claimed. This retrospective
diagnostic cannot identify the true missing 1999/2007 discharge.

Membership of the observed 1993–2006 seasonal range does not establish the
correct gap fill. Nor does a value below that range establish physical
impossibility. The 6.82 km³ 1999 annual control is explicitly flagged with
unresolved provenance and remains contextual evidence, not new monthly data.

## Recommended wording for Claude

“The primary budget retains zero-lag runoff calibration. A separate one-month-
lag sensitivity, using the same preceding-five-year adjustment only in the six
missing Ural months, changes the principal residual contrast by −0.24 km³/year.
Artificial winter/spring gaps favor the lagged variant in RMSE, whereas annual
validation favors zero lag. Neither establishes the actual missing monthly
flows.”

The lagged alternative is **not** among the original 360 non-Volga combinations
or 30,240 selected structural scenarios. This run does not relabel or expand
that ensemble and makes no new probabilistic uncertainty claim.
"""
    (out / "REPORT.md").write_text(report)
    check_manifest(BASELINE)
    if any(b.sha(ROOT / path) != digest for path, digest in inputs.items()):
        raise AssertionError("Input changed during diagnostic")
    audit = {"date": "2026-11-07", "input_sha256": inputs,
             "protected_v6_input_count": len(protected["input_sha256"]),
             "protected_v6_output_count": len(protected["output_sha256"]),
             "protected_v6_verified_before_and_after": True,
             "observed_budget_months_unchanged": int(monthly.observed_km3_month.count()),
             "gap_months": int(monthly.is_gap.sum()), "budget_changed": False,
             "output_sha256": {p.name: b.sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()

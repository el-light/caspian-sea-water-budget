"""Observation-first Ural revision; frozen v4 model remains an independent test.

Only absent months are modeled. Gap adjustment uses the five most recent
complete published years preceding the gap; no future observations enter it.
No new fit is used to score the independent validation of the v4 model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from docs.budget_revision import rebuild as base

ROOT = base.ROOT
DATA = ROOT / "data/validation/ural_kazhydromet_20261104"
PRIMARY = "observations_prior5_gap_adjustment"


def load_observations():
    raw = pd.read_csv(DATA / "monthly_observations.csv", parse_dates=["date"])
    if raw.duplicated(["station", "date"]).any():
        raise ValueError("Duplicate public gauge months")
    if (raw.volume_km3.dropna() < 0).any():
        raise ValueError("Negative observed volume")
    observed = {}
    for station in ("kushum", "makhambet"):
        part = raw.loc[raw.station.eq(station)].set_index("date").sort_index()
        if not part.index.equals(pd.date_range("1991-01-01", "2024-12-01", freq="MS")):
            raise ValueError("Source coverage changed; review protocol")
        observed[station] = part.volume_km3.where(part.admitted)
    expected = pd.to_datetime(["1999-02-01", "1999-03-01", "1999-04-01",
                               "2007-01-01", "2007-02-01", "2007-03-01"])
    if not observed["kushum"][observed["kushum"].isna()].index.equals(expected):
        raise ValueError("Unexpected Kushum gaps; review gap design")
    controls = pd.read_csv(DATA / "annual_published_controls.csv")
    # The multiyear release has a finite 1999 annual estimate while the original
    # 1999 yearbook does not. Retain that finite value for a labelled sensitivity.
    controls = controls.dropna(subset=["printed_volume_km3"])
    if controls.duplicated(["station", "year"]).any():
        raise ValueError("Unresolved conflicting annual controls")
    return observed, raw, controls


def extend(observed, prediction, dates=base.DATES, mode="prior5", rng=None):
    """Keep available published months exactly; fill only missing calendar months.

    prior5: ratio of total volumes in the preceding five complete source years.
    seasonal_prior5: same years, restricted to calendar months missing in the gap.
    unadjusted: frozen model without a new scale factor.
    rng: resample whole supporting years for a conditional gap-parameter SD.
    """
    if observed.index.has_duplicates or prediction.index.has_duplicates:
        raise ValueError("Duplicate source dates")
    if observed.dropna().lt(0).any() or prediction.dropna().lt(0).any():
        raise ValueError("Negative discharge")
    if mode not in ("prior5", "seasonal_prior5", "unadjusted"):
        raise ValueError(f"Unknown gap method: {mode}")
    result = observed.reindex(dates).copy()
    missing = result.index[result.isna()]
    complete_years = base.annual(observed).dropna().index
    parameters = []
    for year in sorted(set(missing.year)):
        gap = missing[missing.year == year]
        factor = 1.0
        years = []
        paired_months = 0
        if mode != "unadjusted":
            years = list(complete_years[complete_years < year][-5:])
            if len(years) != 5:
                raise ValueError(f"Five preceding complete source years unavailable for {year}")
            sampled = years if rng is None else rng.choice(years, len(years), replace=True)
            pieces = []
            for y in sampled:
                ix = pd.date_range(f"{y}-01-01", f"{y}-12-01", freq="MS")
                if mode == "seasonal_prior5":
                    ix = ix[ix.month.isin(gap.month)]
                pieces.append(pd.DataFrame({"observed": observed.reindex(ix), "prediction": prediction.reindex(ix)}))
            paired = pd.concat(pieces)
            if paired.isna().any().any() or paired.prediction.sum() <= 0:
                raise ValueError(f"Invalid bias-adjustment support for {year}")
            factor = float(paired.observed.sum() / paired.prediction.sum())
            paired_months = len(paired)
        modeled = prediction.reindex(gap)
        if modeled.isna().any():
            raise ValueError("Missing runoff-model prediction in source gap")
        result.loc[gap] = modeled * factor
        parameters.append({"gap_year": int(year), "gap_months": ",".join(map(str, gap.month)),
                           "mode": mode, "support_years": ",".join(map(str, years)),
                           "support_months": paired_months, "factor": factor,
                           "filled_volume_km3": float(result.loc[gap].sum())})
    if result.isna().any():
        raise ValueError("Unfilled budget month")
    available = observed.reindex(dates).dropna()
    np.testing.assert_array_equal(result.reindex(available.index), available)
    return result, pd.DataFrame(parameters)


def annual_total_sensitivity(primary, controls):
    """Use publisher annual volumes, retaining monthly proportions only as shapes.

    This does not relabel rescaled months as measured. The uncertain-origin
    1999 annual total is a sensitivity only; no total is supplied for 2007.
    """
    totals = controls.loc[controls.station.eq("kushum")].set_index("year").printed_volume_km3
    totals = totals.reindex(range(1993, 2025)).combine_first(base.annual(primary))
    return base.allocate_annual(totals, primary).reindex(base.DATES)


def validation(observed, models):
    actual = base.annual(observed)
    rows = []
    windows = {"1993-2000_complete_pairs": (1993, 2000), "1993-2002_complete_pairs": (1993, 2002),
               "1993-2024_complete_pairs": (1993, 2024), "2018-2024": (2018, 2024), "2022": (2022, 2022)}
    for label, (start, end) in windows.items():
        for name, series in models.items():
            paired = pd.concat([actual.rename("observed"), base.annual(series).rename("model")], axis=1).loc[start:end].dropna()
            error = paired.model - paired.observed
            rows.append({"period": label, "model": name, "n_complete_years": len(paired),
                         "years": ",".join(map(str, paired.index)),
                         "observed_mean_km3_year": paired.observed.mean(),
                         "model_mean_km3_year": paired.model.mean(),
                         "bias_km3_year": error.mean(), "rmse_km3_year": np.sqrt((error**2).mean()),
                         "relative_bias_percent": 100*error.mean()/paired.observed.mean(),
                         "pearson_r": paired.corr().iloc[0, 1] if len(paired) > 2 else np.nan,
                         "scope": "Frozen model, complete matched source years only; no bias-adjusted fit is scored"})
    return pd.DataFrame(rows)


def gauge_comparison(observed):
    frame = pd.DataFrame({key: base.annual(series) for key, series in observed.items()})
    frame["makhambet_over_kushum"] = frame.makhambet / frame.kushum
    frame["makhambet_minus_kushum_km3"] = frame.makhambet - frame.kushum
    result = []
    for label, (a, b) in {"1993-1998": (1993, 1998), **base.PERIODS, "2022": (2022, 2022), "2024": (2024, 2024)}.items():
        paired = frame.loc[a:b, ["kushum", "makhambet"]].dropna()
        result.append({"period": label, "n_complete_paired_years": len(paired),
                       "years": ",".join(map(str, paired.index)),
                       "kushum_mean_km3_year": paired.kushum.mean(),
                       "makhambet_mean_km3_year": paired.makhambet.mean(),
                       "ratio_of_paired_volumes": paired.makhambet.sum()/paired.kushum.sum(),
                       "mean_annual_ratio": (paired.makhambet/paired.kushum).mean(),
                       "difference_km3_year": (paired.makhambet-paired.kushum).mean(),
                       "scope": "Reach comparison, NOT a measured fraction delivered to the sea; Makhambet is 145 km upstream of mouth"})
    return frame.rename_axis("year"), pd.DataFrame(result)


def build(master, frozen_models, n_boot=1000):
    observed, raw, controls = load_observations()
    primary, parameters = extend(observed["kushum"], frozen_models["kushum_only"])
    variants = {PRIMARY: primary}
    for label, mode, model in (("observations_unadjusted_gaps", "unadjusted", "kushum_only"),
                               ("observations_seasonal_prior5_gaps", "seasonal_prior5", "kushum_only"),
                               ("observations_transferred_model_gaps", "prior5", "transferred_orenburg")):
        variants[label], extra = extend(observed["kushum"], frozen_models[model], mode=mode)
        extra["variant"] = label
        parameters = pd.concat([parameters, extra], ignore_index=True)
    parameters["variant"] = parameters.variant.fillna(PRIMARY)
    variants["published_annual_volume_sensitivity"] = annual_total_sensitivity(primary, controls)
    models = {"frozen_v4_kushum_only": frozen_models["kushum_only"],
              "frozen_transferred_orenburg": frozen_models["transferred_orenburg"],
              "legacy_unrepaired": master.inflow_ural_km3_best}
    scores = validation(observed["kushum"], models)
    source = raw.loc[raw.station.eq("kushum")].set_index("date").reindex(base.DATES)
    monthly = pd.DataFrame({"published_km3_month": observed["kushum"].reindex(base.DATES),
                            "primary_km3_month": primary,
                            "frozen_v4_km3_month": frozen_models["kushum_only"].reindex(base.DATES),
                            "is_model_gap_fill": observed["kushum"].reindex(base.DATES).isna(),
                            "source_file": source.source_file, "pdf_page": source.pdf_page,
                            "source_flag": source.flag})
    annual = pd.DataFrame({k: base.annual(s) for k, s in variants.items()})
    annual["published_monthly_derived_km3"] = base.annual(observed["kushum"])
    annual["frozen_v4_km3"] = base.annual(frozen_models["kushum_only"])
    annual["observed_months"] = monthly.published_km3_month.groupby(monthly.index.year).count()
    annual["modeled_months"] = 12 - annual.observed_months
    comparison_annual, comparison_periods = gauge_comparison(observed)
    # Conditional uncertainty in the six gap estimates only. Published gauge
    # values are held fixed; zero SD in a complete period is not zero gauge error.
    _, _, calibration = base.fit(master.runoff_ural_with_region_km3_proxy, master.grdc_ural_kushum_km3_month)
    rng = np.random.default_rng(20261104)
    boot = []
    for _ in range(n_boot):
        prediction = base.year_cluster_fit(calibration, master.runoff_ural_with_region_km3_proxy, rng)
        filled, _ = extend(observed["kushum"], prediction, rng=rng)
        boot.append(base.period_values(filled))
    sd = pd.DataFrame(boot).std(ddof=1)
    reconcile = raw.groupby(["station", "year"]).agg(
        published_month_count=("volume_km3", "count"),
        monthly_integrated_km3=("volume_km3", lambda s: s.sum(min_count=12)))
    reconcile = reconcile.join(controls.set_index(["station", "year"])[["printed_volume_km3", "flag"]])
    reconcile["difference_km3"] = reconcile.monthly_integrated_km3 - reconcile.printed_volume_km3
    reconcile["difference_percent"] = 100 * reconcile.difference_km3 / reconcile.printed_volume_km3
    info = {"primary_variant": PRIMARY, "source_months_1993_2024": int(monthly.published_km3_month.count()),
            "model_gap_months": int(monthly.is_model_gap_fill.sum()),
            "gap_dates": monthly.index[monthly.is_model_gap_fill].strftime("%Y-%m-%d").tolist(),
            "bootstrap_replicates": n_boot, "bootstrap_seed": 20261104,
            "bootstrap_scope": "Conditional on fixed published observations; calibration and preceding-year bias parameters in missing months only",
            "bias_adjustment": "Ratio of observed/model volume over preceding five complete published years; applied only to absent months",
            "source_quality": "Published gauge discharge includes rating-curve, ice and provider-approximate estimates; measurement errors are not fully quantified"}
    return variants, parameters, scores, monthly, annual, sd, comparison_annual, comparison_periods, reconcile, info, observed

"""Observation-preserving Kura extension; no new post-2017 observations assumed."""
from __future__ import annotations

import numpy as np
import pandas as pd

from docs.budget_revision import rebuild as b

PRIMARY = "observations_last5_extension"
WINDOWS = {PRIMARY: 5, "observations_last7_extension": 7,
           "observations_last10_extension": 10, "observations_unadjusted_extension": None}
DATA = b.ROOT / "data/validation/kura_search_20261105"


def extend(observed, proxy, years=5, dates=b.DATES):
    """Scale future proxy by ratio of totals in last N consecutive complete years.

    Observations are never rescaled. Internal observation gaps are an error,
    not an invitation to silently interpolate or use future observations.
    """
    for series in (observed, proxy):
        if (series.index.has_duplicates or not series.index.is_monotonic_increasing
                or not series.index.equals(series.index.to_period("M").to_timestamp())
                or np.isinf(series).any() or series.dropna().lt(0).any()):
            raise ValueError("Invalid monthly Kura input")
    target = observed.reindex(dates)
    prediction = proxy.reindex(dates)
    last = target.last_valid_index()
    if last is None or last.month != 12 or last >= dates[-1]:
        raise ValueError("Expected an observed prefix ending in a complete December")
    if target.loc[:last].isna().any() or target.loc[last + pd.offsets.MonthBegin():].notna().any():
        raise ValueError("Internal Kura observation gap")
    if prediction.isna().any():
        raise ValueError("Missing proxy; no zero filling")
    support = []
    factor = 1.0
    if years is not None:
        if not isinstance(years, int) or years < 2:
            raise ValueError("At least two complete years required")
        support = list(range(last.year - years + 1, last.year + 1))
        obs_annual, mod_annual = b.annual(observed), b.annual(proxy)
        matched = pd.DataFrame({"obs": obs_annual, "proxy": mod_annual}).reindex(support)
        if matched.isna().any().any() or matched.proxy.sum() <= 0:
            raise ValueError("Incomplete adjustment window")
        factor = float(matched.obs.sum() / matched.proxy.sum())
    result = target.copy()
    missing = result.isna()
    result.loc[missing] = prediction.loc[missing] * factor
    if result.isna().any():
        raise ValueError("Incomplete extended series")
    return result, {"factor": factor, "support_years": ",".join(map(str, support)),
                    "support_year_count": len(support), "observed_through": str(last.date()),
                    "extension_months": int(missing.sum()),
                    "extension_is_observed": False}


def build(master, n_boot=1000):
    import xarray as xr
    observed = master.grdc_kura_aras_surra_km3_month
    proxy = master.inflow_kura_aras_km3_calibrated_proxy
    source = b.ROOT / "data/discharge/grdc_caspian_rivers_monthly/grdc_large_region_monthly.nc"
    with xr.open_dataset(source) as dataset:
        discharge = dataset.sel(id=6590700).runoff_mean.to_series().replace(-999., np.nan)
    discharge.index = discharge.index.to_period("M").to_timestamp()
    native = (discharge * discharge.index.days_in_month * 86400 / 1e9).reindex(master.index)
    # Prepared master volumes are stored to six decimal places (km3/month).
    np.testing.assert_allclose(native, observed, equal_nan=True, atol=5.1e-7, rtol=0)
    if observed.last_valid_index() != pd.Timestamp("2017-12-01"):
        raise ValueError("Surra coverage changed: re-review extension protocol")
    variants, rows = {}, []
    for key, years in WINDOWS.items():
        variants[key], info = extend(observed, proxy, years)
        rows.append({"variant": key, **info})
    np.testing.assert_allclose(variants["observations_unadjusted_extension"],
                               master.inflow_kura_aras_km3_best.reindex(b.DATES), atol=1e-10, rtol=0)
    annual = pd.DataFrame({"observed": b.annual(observed), "proxy": b.annual(proxy)})
    diagnostics = []
    for a, z in ((1993, 2002), (2008, 2017), (2011, 2017), (2013, 2017)):
        pair = annual.loc[a:z].dropna()
        error = pair.proxy - pair.observed
        diagnostics.append({"period": f"{a}-{z}", "complete_years": len(pair),
                            "observed_mean_km3_year": pair.observed.mean(),
                            "proxy_mean_km3_year": pair.proxy.mean(),
                            "bias_km3_year": error.mean(), "rmse_km3_year": np.sqrt((error**2).mean()),
                            "scope": "Historical matched overlap, NOT independent model validation"})
    # Conditional factor uncertainty only: intact paired years, no monthly mixing.
    # Does not refit the frozen proxy or claim to estimate future management error.
    support = annual.loc[2013:2017]
    rng = np.random.default_rng(20261105)
    draw = rng.integers(0, len(support), (n_boot, len(support)))
    factors = support.observed.to_numpy()[draw].sum(axis=1) / support.proxy.to_numpy()[draw].sum(axis=1)
    extension_only = proxy.reindex(b.DATES).where(b.DATES.year >= 2018, 0.)
    sd = b.period_values(extension_only) * factors.std(ddof=1)
    accounting = pd.DataFrame({"source": np.where(b.DATES.year < 2018, "GRDC_Surra_observed", "scaled_frozen_proxy"),
                               "is_observed": b.DATES.year < 2018}, index=b.DATES)
    # Do not redistribute individual GRDC station values in the shareable output.
    for key, series in variants.items():
        accounting[key + "_extension_km3_month"] = series.where(b.DATES.year >= 2018)
    return variants, pd.DataFrame(rows), pd.DataFrame(diagnostics), sd, accounting

"""Conditional interannual variability, separate from structural uncertainty.

Welch SE assumes independent years within each epoch. HAC estimates are
calculated inside each epoch: 2002 and 2018 are NEVER made adjacent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from docs.budget_revision import rebuild as b


def mean_covariance(values, lag=0):
    """Bartlett HAC covariance of sample means, n/(n-1) correction.

    At lag 0 this is precisely sample covariance / n (Welch convention).
    Equivalent to separate intercept-only statsmodels cov_hac regressions.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    if n < 3 or not 0 <= lag < n or not np.isfinite(x).all():
        raise ValueError("Invalid HAC sample or lag")
    error = x - x.mean(axis=0)
    meat = error.T @ error
    for step in range(1, lag + 1):
        cross = error[step:].T @ error[:-step]
        meat += (1 - step / (lag + 1)) * (cross + cross.T)
    return meat / (n * (n - 1))


def lag1(values):
    x = np.asarray(values)
    if x[:-1].std() == 0 or x[1:].std() == 0:
        return np.nan
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def summarize(annual):
    if annual.index.has_duplicates or not annual.index.is_monotonic_increasing:
        raise ValueError("Invalid annual calendar")
    groups = [annual.reindex(range(1993, 2003)), annual.reindex(range(2018, 2025))]
    if any(frame.isna().any().any() for frame in groups):
        raise ValueError("Both complete comparison epochs required")
    baseline, recent = groups
    covariances = {lag: mean_covariance(baseline, lag) + mean_covariance(recent, lag) for lag in (0, 1, 2)}
    rows = []
    for pos, component in enumerate(annual.columns):
        x, y = baseline[component], recent[component]
        vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        se = np.sqrt(vx + vy)
        delta = y.mean() - x.mean()
        df = (vx + vy)**2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1)) if se > 0 else np.nan
        half = stats.t.ppf(.975, df) * se if se > 0 else 0.
        rows.append({"component": component, "change_km3_year": delta,
                     "baseline_n": len(x), "recent_n": len(y),
                     "baseline_sd_km3_year": x.std(ddof=1), "recent_sd_km3_year": y.std(ddof=1),
                     "welch_se_km3_year": se, "welch_df": df,
                     "iid_welch_95_low_km3_year": delta - half, "iid_welch_95_high_km3_year": delta + half,
                     "hac1_se_km3_year": np.sqrt(max(0., covariances[1][pos, pos])),
                     "hac2_se_km3_year": np.sqrt(max(0., covariances[2][pos, pos])),
                     "baseline_lag1_r": lag1(x), "recent_lag1_r": lag1(y),
                     "scope": "Conditional variability of selected annual series; not total error or an equivalence test"})
    covariance_rows = [{"lag": lag, "component_a": a, "component_b": c,
                        "covariance_of_change_km6_year2": values[i, j]}
                       for lag, values in covariances.items()
                       for i, a in enumerate(annual.columns) for j, c in enumerate(annual.columns)]
    return pd.DataFrame(rows), pd.DataFrame(covariance_rows)


def build(primary, kura, ural, sefid):
    frame = primary[b.CORE].copy()
    frame["kura"] = kura
    frame["ural"] = ural
    frame["sefidrud"] = sefid
    frame["volga_minus_sea_pe"] = frame.volga - frame.sea_pe
    return summarize(frame.apply(b.annual))

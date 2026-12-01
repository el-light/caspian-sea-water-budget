"""Strict calendar and missing-data rules for scientific budget accounting.

Unknown flux is not zero. A known subtotal is not a complete water budget.
These checks do not validate gauge-to-mouth routing or reanalysis physics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from caspian_review_checks import monthly_ordinals

INFLOW_COLUMNS = tuple(f"inflow_{key}_km3_best" for key in
                       ("volga", "kura_aras", "ural", "terek", "sulak", "sefirdroor", "atrek", "emba"))
REQUIRED_BUDGET_COLUMNS = frozenset(INFLOW_COLUMNS) | {
    "estimated_river_inflow_km3", "estimated_nonvolga_inflow_km3",
    "estimated_balance_km3", "water_balance_residual_km3",
    "caspian_volume_km3", "caspian_storage_change_km3", "caspian_level_cm",
    "caspian_area_km2", "p_sea_km3", "e_sea_km3", "pe_sea_km3",
} | {c.replace("_km3_best", suffix) for c in INFLOW_COLUMNS
     for suffix in ("_source", "_km3_calibrated_proxy")}


def validate_months(index):
    monthly_ordinals(index)
    if not index.equals(index.to_period("M").to_timestamp()):
        raise ValueError("Monthly keys must be month starts without a timezone")


def period_frame(df, start, end):
    """Retain the specified duration even if rows or whole years are missing."""
    validate_months(df.index)
    bounds = pd.DatetimeIndex([start, end])
    if not bounds.equals(bounds.to_period("M").to_timestamp()) or bounds[1] < bounds[0]:
        raise ValueError("Invalid monthly period bounds")
    return df.reindex(pd.date_range(start, end, freq="MS", name=df.index.name)).copy()


def numeric(series):
    values = pd.to_numeric(series, errors="raise")
    if np.isinf(values.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values are not physical fluxes")
    return values


def strict_sum(series):
    values = numeric(series)
    return float(values.sum()) if len(values) and values.notna().all() else np.nan


def delta_direction(delta):
    if not np.isfinite(delta):
        return "unavailable"
    return "worsens_decline" if delta < 0 else "offsets_decline" if delta > 0 else "unchanged"


def fill_isolated_monthly_gaps(series):
    """Only a single missing month bracketed by two finite adjacent months.

    pandas interpolate(limit=1) alone also fills part of a longer gap.
    """
    validate_months(series.index)
    values = numeric(series)
    if values.empty:
        return values.copy()
    grid = values.reindex(pd.date_range(values.index[0], values.index[-1], freq="MS"))
    eligible = grid.isna() & grid.shift(1).notna() & grid.shift(-1).notna()
    filled = grid.where(~eligible, grid.interpolate(method="time", limit_area="inside"))
    return filled.reindex(series.index).rename(series.name)


def _composition_row(values, sources):
    values = numeric(values)
    known = values.notna()
    labels = ("observed", "calibrated_proxy", "raw_proxy")
    source = sources.where(known & sources.isin(labels), "missing")
    missing = int(source.eq("missing").sum())
    missing_values = int((~known).sum())
    classified_total = float(values.loc[source.isin(labels)].sum())
    complete = missing == 0
    row = {
        "total_inflow_km3": strict_sum(values),
        "known_subtotal_km3": float(values.loc[known].sum()),
        "valid_value_months": int(known.sum()),
        "basin_month_slots": len(values),
        "missing_months": missing,
        "missing_value_months": missing_values,
        "unclassified_value_months": missing - missing_values,
        "missing_fraction": missing/len(values),
        "missing_value_fraction": missing_values/len(values),
        "missing_inflow_km3": np.nan if missing_values else 0.,
        "unclassified_known_inflow_km3": float(values.loc[known & source.eq("missing")].sum()),
        "status": "incomplete_inflow" if missing_values else "unclassified_source" if missing else "ok",
    }
    for label in labels:
        volume = float(values.loc[source.eq(label)].sum())
        row[f"{label}_months"] = int(source.eq(label).sum())
        row[f"{label}_inflow_km3"] = volume
        fraction = volume/classified_total if classified_total else np.nan
        row[f"{label}_fraction"] = fraction if complete else np.nan
        row[f"{label}_fraction_of_classified_known_volume"] = fraction
    return row


def source_composition(df, specs, periods):
    """All expected basin-month slots count, including absent basin columns."""
    rows = []
    for period, start, end in periods:
        sub = period_frame(df, start, end)
        values, sources, basin_rows = [], [], []
        for basin, label, inflow_col, source_col in specs:
            v = sub.get(inflow_col, pd.Series(np.nan, index=sub.index))
            s = sub.get(source_col, pd.Series(None, index=sub.index, dtype=object))
            values.append(v)
            sources.append(s)
            basin_rows.append({"period": period, "basin": basin, "basin_label": label,
                               "record_type": "basin", **_composition_row(v, s)})
        aggregate = {"period": period, "basin": "all", "basin_label": "All basins",
                     "record_type": "aggregate",
                     **_composition_row(pd.concat(values, ignore_index=True),
                                        pd.concat(sources, ignore_index=True))}
        total = aggregate["total_inflow_km3"]
        for row in [*basin_rows, aggregate]:
            row["share_of_period_total_inflow"] = row["total_inflow_km3"]/total if np.isfinite(total) and total else np.nan
        rows.extend([*basin_rows, aggregate])
    return pd.DataFrame(rows)


def calendar_boundary_storage(volume):
    """Sensitivity, NOT observed endpoints: V(monthly mean level) as midpoint state.

    Linear interpolation only between adjacent finite midpoint volumes gives
    month-start states. Monthly storage is then next boundary minus this boundary.
    No extrapolation, no bridging missing months; actual month lengths are used.
    """
    validate_months(volume.index)
    values = numeric(volume)
    if values.empty:
        raise ValueError("No monthly volumes")
    values = values.reindex(pd.date_range(values.index[0], values.index[-1], freq="MS"))
    previous_days = (values.index - pd.offsets.MonthBegin(1)).days_in_month.to_numpy()
    current_days = values.index.days_in_month.to_numpy()
    fraction = previous_days/(previous_days + current_days)
    boundary = values.shift(1) + fraction*(values-values.shift(1))
    return pd.DataFrame({"volume_from_monthly_mean_level_km3": values,
                         "midpoint_assumption_boundary_volume_km3": boundary,
                         "calendar_storage_sensitivity_km3": boundary.shift(-1)-boundary})

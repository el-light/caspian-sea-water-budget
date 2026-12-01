from __future__ import annotations

import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MPL_CACHE_DIR = ROOT / ".mpl-cache"
XDG_CACHE_DIR = ROOT / ".cache"
MPL_CACHE_DIR.mkdir(exist_ok=True)
XDG_CACHE_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(XDG_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from caspian_budget_integrity import (
    delta_direction, period_frame, source_composition, validate_months,
)
from scipy.stats import linregress

from caspian_pipeline_config import (
    ARTICLE_FIGURE_DIR,
    ATTRIBUTION_DATASET_PATH,
    ATTRIBUTION_PERIODS,
    BALANCE_BASIN_KEYS,
    COMPONENT_ANALYSIS_DIR,
    DIAGNOSTIC_DIR,
    MASTER_DATASET_PATH,
    PERIOD_ATTRIBUTION_PATH,
    ensure_output_dirs,
)


MAIN_CAUSE_MD = COMPONENT_ANALYSIS_DIR / "main_cause_summary.md"
MAIN_CAUSE_CSV = COMPONENT_ANALYSIS_DIR / "main_cause_summary.csv"
PERIOD_COMPONENT_PATH = COMPONENT_ANALYSIS_DIR / "era5_component_period_summary.csv"
BASIN_SLOPES_PATH = COMPONENT_ANALYSIS_DIR / "era5_land_basin_component_slopes.csv"
WATERFALL_PATH = COMPONENT_ANALYSIS_DIR / "driver_contribution_waterfall.csv"
LAG_CORR_PATH = COMPONENT_ANALYSIS_DIR / "lag_correlation_summary.csv"
ANNUAL_COMPONENT_PATH = COMPONENT_ANALYSIS_DIR / "annual_component_summary.csv"
VALIDATION_PATH = COMPONENT_ANALYSIS_DIR / "component_analysis_validation.csv"
LEVEL_DECLINE_PATH = COMPONENT_ANALYSIS_DIR / "water_level_decline_cm_per_year.csv"
OVERALL_PATTERN_MD = COMPONENT_ANALYSIS_DIR / "overall_decline_pattern.md"
OVERALL_PATTERN_CSV = COMPONENT_ANALYSIS_DIR / "overall_decline_pattern.csv"
ROLLING_DECLINE_RATE_PATH = COMPONENT_ANALYSIS_DIR / "rolling_decline_rate_cm_per_year.csv"
INFLOW_SOURCE_COMPOSITION_CSV = COMPONENT_ANALYSIS_DIR / "inflow_source_composition_by_period.csv"
INFLOW_SOURCE_COMPOSITION_MD = COMPONENT_ANALYSIS_DIR / "inflow_source_composition_by_period.md"

BASELINE_PERIOD = "1993-2002"
RECENT_PERIOD = "2018-2025"
LAGS = (0, 1, 3, 6, 12, 24)
MIN_ANNUAL_MONTHS = 12

BASIN_LABELS = {
    "volga": "Volga",
    "kura_araks": "Kura/Aras",
    "ural_with_region": "Ural with region",
    "terek": "Terek",
    "sulak": "Sulak",
    "sefirdroor": "Sefidrud",
    "atrek": "Atrek",
    "emba": "Emba",
}

INFLOW_COLUMNS = {
    "volga": "inflow_volga_km3_best",
    "kura_araks": "inflow_kura_aras_km3_best",
    "ural_with_region": "inflow_ural_km3_best",
    "terek": "inflow_terek_km3_best",
    "sulak": "inflow_sulak_km3_best",
    "sefirdroor": "inflow_sefirdroor_km3_best",
    "atrek": "inflow_atrek_km3_best",
    "emba": "inflow_emba_km3_best",
}

INFLOW_SOURCE_SPECS = (
    ("volga", "Volga", "inflow_volga_km3_best", "inflow_volga_source"),
    ("kura_araks", "Kura/Aras", "inflow_kura_aras_km3_best", "inflow_kura_aras_source"),
    ("ural_with_region", "Ural with region", "inflow_ural_km3_best", "inflow_ural_source"),
    ("terek", "Terek", "inflow_terek_km3_best", "inflow_terek_source"),
    ("sulak", "Sulak", "inflow_sulak_km3_best", "inflow_sulak_source"),
    ("sefirdroor", "Sefidrud", "inflow_sefirdroor_km3_best", "inflow_sefirdroor_source"),
    ("atrek", "Atrek", "inflow_atrek_km3_best", "inflow_atrek_source"),
    ("emba", "Emba", "inflow_emba_km3_best", "inflow_emba_source"),
)

DISPLAY_NAMES = {
    "caspian_storage_change_km3": "Observed storage change",
    "pe_sea_km3": "Sea P-E",
    "estimated_river_inflow_km3": "Total river inflow",
    "inflow_volga_km3_best": "Volga inflow",
    "estimated_nonvolga_inflow_km3": "Non-Volga inflow",
    "water_balance_residual_km3": "Residual / unclosed balance",
    "p_sea_km3": "Sea precipitation",
    "e_sea_km3": "Sea evaporation",
    "t2m_sea_c": "Sea 2m temperature",
    "wind_speed_sea_ms": "Sea wind speed",
}


plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 220,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def log(message: str) -> None:
    print(message, flush=True)


def read_monthly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" not in df.columns:
        raise ValueError(f"{path} has no date column")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def savefig(fig: plt.Figure, stem: str, directory: Path = ARTICLE_FIGURE_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def display_name(name: str) -> str:
    return DISPLAY_NAMES.get(name, BASIN_LABELS.get(name, name))


def require_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        rows.append(
            {
                "check": f"required_column_{col}",
                "status": "pass" if col in df.columns else "fail",
                "value": col,
                "notes": "required for component attribution",
            }
        )
    return pd.DataFrame(rows)


def years_in_period(months: int) -> float:
    return float(months) / 12.0


def period_slice(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return period_frame(df, start, end)


def annual_summary(df: pd.DataFrame) -> pd.DataFrame:
    validate_months(df.index)
    flux_cols = [
        c
        for c in [
            "caspian_storage_change_km3",
            "p_sea_km3",
            "e_sea_km3",
            "pe_sea_km3",
            "estimated_river_inflow_km3",
            "inflow_volga_km3_best",
            "estimated_nonvolga_inflow_km3",
            "water_balance_residual_km3",
            *[f"runoff_{key}_km3_proxy" for key in BALANCE_BASIN_KEYS],
            *[INFLOW_COLUMNS[key] for key in BALANCE_BASIN_KEYS if key in INFLOW_COLUMNS],
        ]
        if c in df.columns
    ]
    mean_cols = [
        c
        for c in [
            "t2m_sea_c",
            "sst_sea_c",
            "wind_speed_sea_ms",
            "aquastat_caspian_countries_total_water_withdrawal_km3_year",
            "reservoir_caspian_basin_capacity_km3_cumulative",
            *[f"t2m_{key}_c" for key in BALANCE_BASIN_KEYS],
            *[f"snow_depth_{key}_m" for key in BALANCE_BASIN_KEYS],
            *[f"soil_moisture_{key}_total" for key in BALANCE_BASIN_KEYS],
        ]
        if c in df.columns
    ]
    flux_cols = list(dict.fromkeys(flux_cols))
    annual_flux = df[flux_cols].resample("YS").sum(min_count=MIN_ANNUAL_MONTHS)
    annual_mean = df[mean_cols].resample("YS").mean()
    annual_mean = annual_mean.where(df[mean_cols].resample("YS").count() >= MIN_ANNUAL_MONTHS)
    out = annual_flux.join(annual_mean, how="outer")
    out.index.name = "date"
    return out


def build_period_component_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, start, end in ATTRIBUTION_PERIODS:
        period_start = pd.Timestamp(start)
        period_end = pd.Timestamp(end)
        boundary_start = period_start - pd.offsets.MonthBegin(1)
        sub = period_slice(df, start, end)
        months = len(sub)
        years = years_in_period(months)
        if "caspian_level_cm" in df.columns and {boundary_start, period_end} <= set(df.index):
            endpoints = pd.to_numeric(df.loc[[boundary_start, period_end], "caspian_level_cm"], errors="coerce")
            level_change_cm = float(endpoints.iloc[1] - endpoints.iloc[0]) if endpoints.notna().all() else np.nan
        else:
            level_change_cm = np.nan
        row = {
            "period": label,
            "start": start,
            "end": end,
            "level_change_start": str(boundary_start.date()),
            "months": months,
            "years": years,
            "level_change_cm": level_change_cm,
        }
        row["level_change_cm_per_year"] = row["level_change_cm"] / years if np.isfinite(row["level_change_cm"]) and years else np.nan
        sum_map = {
            "storage_change_km3_year": "caspian_storage_change_km3",
            "p_sea_km3_year": "p_sea_km3",
            "e_sea_km3_year": "e_sea_km3",
            "pe_sea_km3_year": "pe_sea_km3",
            "river_inflow_km3_year": "estimated_river_inflow_km3",
            "volga_inflow_km3_year": "inflow_volga_km3_best",
            "nonvolga_inflow_km3_year": "estimated_nonvolga_inflow_km3",
            "residual_km3_year": "water_balance_residual_km3",
        }
        for out_col, src_col in sum_map.items():
            total = pd.to_numeric(sub[src_col], errors="coerce").sum(min_count=months) if src_col in sub.columns else np.nan
            row[out_col] = float(total / years) if np.isfinite(total) and years else np.nan
        mean_map = {
            "t2m_sea_c_mean": "t2m_sea_c",
            "sst_sea_c_mean": "sst_sea_c",
            "wind_speed_sea_ms_mean": "wind_speed_sea_ms",
            "withdrawals_km3_year_mean": "aquastat_caspian_countries_total_water_withdrawal_km3_year",
            "reservoir_capacity_km3_mean": "reservoir_caspian_basin_capacity_km3_cumulative",
        }
        for out_col, src_col in mean_map.items():
            row[out_col] = float(sub[src_col].mean(skipna=True)) if src_col in sub.columns else np.nan
        for key in BALANCE_BASIN_KEYS:
            for out_prefix, src_col in (
                ("runoff_km3_year", f"runoff_{key}_km3_proxy"),
                ("p_cm_year", f"p_{key}_cm"),
                ("e_cm_year", f"e_{key}_cm"),
                ("pe_cm_year", f"pe_{key}_cm"),
            ):
                if src_col in sub.columns:
                    total = pd.to_numeric(sub[src_col], errors="coerce").sum(min_count=months)
                    row[f"{key}_{out_prefix}"] = float(total / years) if np.isfinite(total) and years else np.nan
            for out_prefix, src_col in (
                ("snow_m_mean", f"snow_depth_{key}_m"),
                ("soil_total_mean", f"soil_moisture_{key}_total"),
                ("t2m_c_mean", f"t2m_{key}_c"),
            ):
                if src_col in sub.columns:
                    row[f"{key}_{out_prefix}"] = float(sub[src_col].mean(skipna=True))
        rows.append(row)

    summary = pd.DataFrame(rows)
    baseline = summary.loc[summary["period"].eq(BASELINE_PERIOD)].iloc[0]
    delta_cols = [
        c
        for c in summary.columns
        if c
        not in {
            "period",
            "start",
            "end",
            "months",
            "years",
        }
        and pd.api.types.is_numeric_dtype(summary[c])
    ]
    for col in delta_cols:
        summary[f"{col}_delta_vs_{BASELINE_PERIOD}"] = summary[col] - baseline[col]
    return summary


def build_overall_decline_pattern(df: pd.DataFrame, period_summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    level = df["caspian_level_cm"].dropna()
    if len(level) < 24:
        raise ValueError("Not enough level data to describe overall decline pattern")

    full_years = (level.index[-1] - level.index[0]).days / 365.25
    x = level.index.year + (level.index.month - 1) / 12.0
    fit = linregress(x.to_numpy(dtype=float), level.to_numpy(dtype=float))
    full_change_cm = float(level.iloc[-1] - level.iloc[0])
    baseline_rate = float(
        period_summary.loc[period_summary["period"].eq(BASELINE_PERIOD), "level_change_cm_per_year"].iloc[0]
    )

    rows = [
        {
            "segment": "full_record",
            "phase": "overall nonlinear decline",
            "start": str(level.index[0].date()),
            "end": str(level.index[-1].date()),
            "endpoint_start": str(level.index[0].date()),
            "endpoint_end": str(level.index[-1].date()),
            "months": int(len(level)),
            "years": float(full_years),
            "level_start_cm": float(level.iloc[0]),
            "level_end_cm": float(level.iloc[-1]),
            "level_change_cm": full_change_cm,
            "level_change_m": full_change_cm / 100.0,
            "endpoint_rate_cm_per_year": full_change_cm / full_years,
            "linear_slope_cm_per_year": float(fit.slope),
            "linear_r2": float(fit.rvalue**2),
            "rate_vs_1993_2002_abs": np.nan,
            "share_of_total_drop_abs": 1.0,
        }
    ]

    phase_labels = {
        "1993-2002": "slow decline",
        "2003-2010": "slow-to-moderate decline",
        "2011-2017": "accelerated decline",
        "2018-2025": "rapid / crisis decline",
    }
    for _, row in period_summary.iterrows():
        rate = float(row["level_change_cm_per_year"])
        endpoint_start = pd.Timestamp(row["level_change_start"])
        endpoint_end = pd.Timestamp(row["end"])
        endpoint_levels = pd.to_numeric(df.loc[[endpoint_start, endpoint_end], "caspian_level_cm"], errors="coerce")
        rows.append(
            {
                "segment": row["period"],
                "phase": phase_labels.get(row["period"], "period"),
                "start": row["start"],
                "end": row["end"],
                "endpoint_start": str(endpoint_start.date()),
                "endpoint_end": str(endpoint_end.date()),
                "months": int(row["months"]),
                "years": float(row["years"]),
                "level_start_cm": float(endpoint_levels.iloc[0]),
                "level_end_cm": float(endpoint_levels.iloc[1]),
                "level_change_cm": float(row["level_change_cm"]),
                "level_change_m": float(row["level_change_cm"]) / 100.0,
                "endpoint_rate_cm_per_year": rate,
                "linear_slope_cm_per_year": np.nan,
                "linear_r2": np.nan,
                "rate_vs_1993_2002_abs": abs(rate) / abs(baseline_rate) if baseline_rate else np.nan,
                "share_of_total_drop_abs": abs(float(row["level_change_cm"])) / abs(full_change_cm) if full_change_cm else np.nan,
            }
        )

    rolling_rows = []
    for window in (36, 60):
        for end_idx in range(window - 1, len(level)):
            sub = level.iloc[end_idx - window + 1 : end_idx + 1]
            if sub.notna().sum() < max(24, int(window * 0.8)):
                continue
            sx = sub.index.year + (sub.index.month - 1) / 12.0
            sfit = linregress(sx.to_numpy(dtype=float), sub.to_numpy(dtype=float))
            rolling_rows.append(
                {
                    "date": sub.index[-1],
                    "window_months": window,
                    "decline_rate_cm_per_year": float(sfit.slope),
                    "r2": float(sfit.rvalue**2),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(rolling_rows)


def write_overall_pattern_summary(pattern: pd.DataFrame) -> None:
    full = pattern.loc[pattern["segment"].eq("full_record")].iloc[0]
    periods = pattern.loc[pattern["segment"].ne("full_record")].copy()
    recent = periods.loc[periods["segment"].eq(RECENT_PERIOD)].iloc[0]
    baseline = periods.loc[periods["segment"].eq(BASELINE_PERIOD)].iloc[0]
    lines = [
        "# Overall Caspian Sea-Level Decline Pattern",
        "",
        "## Headline",
        "",
        (
            f"From `{full['start']}` to `{full['end']}`, the Caspian Sea level fell by "
            f"`{full['level_change_cm']:.1f} cm` (`{full['level_change_m']:.2f} m`)."
        ),
        (
            f"The full-record endpoint rate is `{full['endpoint_rate_cm_per_year']:.2f} cm/year`; "
            f"the linear trend is `{full['linear_slope_cm_per_year']:.2f} cm/year` "
            f"with `R2={full['linear_r2']:.2f}`."
        ),
        "",
        "## Pattern",
        "",
        "The decline is not uniform. It has a clear acceleration pattern:",
        "",
    ]
    for _, row in periods.iterrows():
        lines.append(
            f"- `{row['segment']}` ({row['phase']}): `{row['level_change_cm']:.1f} cm`, "
            f"`{row['endpoint_rate_cm_per_year']:.2f} cm/year`."
        )
    lines.extend(
        [
            "",
            "## Recent Acceleration",
            "",
            (
                f"The recent `{RECENT_PERIOD}` decline rate is `{recent['endpoint_rate_cm_per_year']:.2f} cm/year`, "
                f"about `{recent['rate_vs_1993_2002_abs']:.1f}x` faster than `{BASELINE_PERIOD}` "
                f"(`{baseline['endpoint_rate_cm_per_year']:.2f} cm/year`)."
            ),
            "",
            "## Meeting Phrase",
            "",
            (
                "The overall pattern is an accelerating, nonlinear fall: slow decline through 2010, "
                "clear acceleration in 2011-2017, and rapid decline in 2018-2025."
            ),
        ]
    )
    OVERALL_PATTERN_MD.write_text("\n".join(lines) + "\n")


def plot_overall_decline_pattern(df: pd.DataFrame, pattern: pd.DataFrame) -> None:
    level = df["caspian_level_cm"].dropna() / 100.0
    periods = pattern.loc[pattern["segment"].ne("full_record")].copy()
    colors = {
        "1993-2002": "#56B4E9",
        "2003-2010": "#009E73",
        "2011-2017": "#E69F00",
        "2018-2025": "#D55E00",
    }
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(level.index, level.values, color="black", lw=1.4, label="Monthly level")
    for _, row in periods.iterrows():
        start = pd.Timestamp(row["start"])
        end = pd.Timestamp(row["end"])
        ax.axvspan(start, end, color=colors.get(row["segment"], "#999999"), alpha=0.14)
        sub = level.loc[start:end].dropna()
        if len(sub) >= 12:
            x = sub.index.year + (sub.index.month - 1) / 12.0
            fit = linregress(x.to_numpy(dtype=float), sub.to_numpy(dtype=float))
            fitted = fit.intercept + fit.slope * x
            ax.plot(sub.index, fitted, color=colors.get(row["segment"], "#999999"), lw=2.4)
        midpoint = start + (end - start) / 2
        ax.text(
            midpoint,
            level.loc[start:end].max() + 0.03,
            f"{row['segment']}\n{row['endpoint_rate_cm_per_year']:.2f} cm/yr",
            ha="center",
            va="bottom",
            fontsize=8,
            color=colors.get(row["segment"], "black"),
        )
    ax.set_title("Overall Caspian Sea-level decline pattern")
    ax.set_ylabel("Sea level [m]")
    ax.set_xlabel("Year")
    ax.legend(loc="upper right")
    savefig(fig, "fig19_overall_decline_pattern")


def plot_rolling_decline_rate(rolling: pd.DataFrame, pattern: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(13, 5))
    for window, color in ((36, "#0072B2"), (60, "#D55E00")):
        sub = rolling.loc[rolling["window_months"].eq(window)].copy()
        if sub.empty:
            continue
        ax.plot(pd.to_datetime(sub["date"]), sub["decline_rate_cm_per_year"], color=color, lw=1.8, label=f"{window}-month rolling trend")
    ax.axhline(0, color="black", lw=0.8)
    period_rates = pattern.loc[pattern["segment"].isin([BASELINE_PERIOD, RECENT_PERIOD])].set_index("segment")
    if BASELINE_PERIOD in period_rates.index:
        rate = float(period_rates.loc[BASELINE_PERIOD, "endpoint_rate_cm_per_year"])
        ax.axhline(rate, color="#999999", lw=0.8, ls="--", label=f"{BASELINE_PERIOD} rate")
    if RECENT_PERIOD in period_rates.index:
        rate = float(period_rates.loc[RECENT_PERIOD, "endpoint_rate_cm_per_year"])
        ax.axhline(rate, color="#D55E00", lw=0.8, ls=":", label=f"{RECENT_PERIOD} rate")
    ax.set_title("Rolling Caspian sea-level decline rate")
    ax.set_ylabel("cm/year")
    ax.set_xlabel("Window end date")
    ax.legend()
    savefig(fig, "fig20_rolling_decline_rate_cm_per_year")


def build_waterfall(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add_comparison(reference_period: str, target_period: str) -> None:
        ref = summary.loc[summary["period"].eq(reference_period)].iloc[0]
        target = summary.loc[summary["period"].eq(target_period)].iloc[0]
        components = [
            ("observed_storage", "storage_change_km3_year", "Observed storage change"),
            ("sea_pe", "pe_sea_km3_year", "Sea P-E"),
            ("volga_inflow", "volga_inflow_km3_year", "Volga inflow"),
            ("nonvolga_inflow", "nonvolga_inflow_km3_year", "Non-Volga inflow"),
            ("residual", "residual_km3_year", "Residual / unclosed balance"),
        ]
        observed_delta = target["storage_change_km3_year"] - ref["storage_change_km3_year"]
        for key, col, label in components:
            delta = target[col] - ref[col]
            share = delta / observed_delta if np.isfinite(observed_delta) and abs(observed_delta) > 1e-9 else np.nan
            rows.append(
                {
                    "comparison": f"{reference_period}_to_{target_period}",
                    "reference_period": reference_period,
                    "target_period": target_period,
                    "component": key,
                    "component_label": label,
                    "reference_km3_year": ref[col],
                    "target_km3_year": target[col],
                    "delta_km3_year": delta,
                    "observed_delta_km3_year": observed_delta,
                    "share_of_observed_delta": share,
                    "direction": delta_direction(delta),
                }
            )

    add_comparison(BASELINE_PERIOD, "2011-2017")
    add_comparison(BASELINE_PERIOD, RECENT_PERIOD)
    add_comparison("2003-2010", "2011-2017")
    add_comparison("2003-2010", RECENT_PERIOD)
    return pd.DataFrame(rows)


def trend_result(series: pd.Series, min_n: int = 8) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < min_n or s.std() == 0:
        return {
            "n_years": len(s),
            "slope_per_year": np.nan,
            "slope_per_decade": np.nan,
            "standardized_slope_per_decade": np.nan,
            "r2": np.nan,
            "p_value": np.nan,
            "mean": float(s.mean()) if len(s) else np.nan,
            "std": float(s.std()) if len(s) else np.nan,
        }
    years = s.index.year + (s.index.month - 1) / 12.0
    fit = linregress(years.to_numpy(dtype=float), s.to_numpy(dtype=float))
    std = float(s.std())
    slope_decade = float(fit.slope * 10.0)
    return {
        "n_years": len(s),
        "slope_per_year": float(fit.slope),
        "slope_per_decade": slope_decade,
        "standardized_slope_per_decade": slope_decade / std if std > 0 else np.nan,
        "r2": float(fit.rvalue**2),
        "p_value": float(fit.pvalue),
        "mean": float(s.mean()),
        "std": std,
    }


def build_basin_component_slopes(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key in BALANCE_BASIN_KEYS:
        specs = [
            ("precipitation", f"p_{key}_cm", "annual_sum", "cm/year"),
            ("evapotranspiration", f"e_{key}_cm", "annual_sum", "cm/year"),
            ("p_minus_e", f"pe_{key}_cm", "annual_sum", "cm/year"),
            ("runoff", f"runoff_{key}_mm", "annual_sum", "mm/year"),
            ("snow_depth", f"snow_depth_{key}_m", "annual_mean", "m"),
            ("soil_moisture", f"soil_moisture_{key}_total", "annual_mean", "native"),
            ("temperature", f"t2m_{key}_c", "annual_mean", "degC"),
        ]
        for component, col, aggregation, unit in specs:
            if col not in df.columns:
                rows.append(
                    {
                        "basin": key,
                        "basin_label": BASIN_LABELS.get(key, key),
                        "component": component,
                        "source_column": col,
                        "aggregation": aggregation,
                        "unit": unit,
                        "status": "missing",
                    }
                )
                continue
            if aggregation == "annual_sum":
                annual = df[col].resample("YS").sum(min_count=MIN_ANNUAL_MONTHS)
            else:
                annual = df[col].resample("YS").mean()
                annual = annual.where(df[col].resample("YS").count() >= MIN_ANNUAL_MONTHS)
            res = trend_result(annual)
            rows.append(
                {
                    "basin": key,
                    "basin_label": BASIN_LABELS.get(key, key),
                    "component": component,
                    "source_column": col,
                    "aggregation": aggregation,
                    "unit": unit,
                    "status": "ok" if np.isfinite(res["slope_per_year"]) else "insufficient",
                    **res,
                }
            )
    return pd.DataFrame(rows)


def build_lag_correlations(df: pd.DataFrame) -> pd.DataFrame:
    drivers = {
        "Sea P-E": "pe_sea_km3",
        "Sea precipitation": "p_sea_km3",
        "Sea evaporation": "e_sea_km3",
        "Sea temperature": "t2m_sea_c",
        "Sea wind speed": "wind_speed_sea_ms",
        "Total river inflow": "estimated_river_inflow_km3",
        "Volga inflow": "inflow_volga_km3_best",
        "Non-Volga inflow": "estimated_nonvolga_inflow_km3",
        "Human withdrawals": "aquastat_caspian_countries_total_water_withdrawal_km3_year",
    }
    target_col = "caspian_storage_change_km3"
    rows = []
    target = df[target_col]
    for label, col in drivers.items():
        if col not in df.columns:
            rows.append({"driver": label, "source_column": col, "lag_months": np.nan, "status": "missing"})
            continue
        for lag in LAGS:
            shifted = df[col].shift(lag)
            pair = pd.concat([target, shifted], axis=1).dropna()
            if len(pair) < 24 or pair.iloc[:, 1].std() == 0:
                r = np.nan
            else:
                r = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
            rows.append(
                {
                    "driver": label,
                    "source_column": col,
                    "lag_months": lag,
                    "status": "ok" if np.isfinite(r) else "insufficient",
                    "r": r,
                    "n": len(pair),
                    "interpretation": "driver leads storage by lag months",
                }
            )
    return pd.DataFrame(rows)


def build_inflow_source_composition(df: pd.DataFrame) -> pd.DataFrame:
    return source_composition(df, INFLOW_SOURCE_SPECS, ATTRIBUTION_PERIODS)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No rows available._"
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for _, row in df[columns].iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                value = "" if not np.isfinite(value) else f"{value:.3f}"
            cells.append(str(value))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *body])


def write_inflow_source_composition_summary(composition: pd.DataFrame) -> None:
    aggregate = composition.loc[composition["record_type"].eq("aggregate")].copy()
    recent = composition.loc[
        composition["record_type"].eq("basin") & composition["period"].eq(RECENT_PERIOD)
    ].copy()
    lines = [
        "# River Inflow Source Composition by Period",
        "",
        "This summary separates river inflow into directly observed discharge, calibrated runoff proxy, raw runoff proxy, and missing source status.",
        "",
        "Full-budget volume fractions require every expected value and source. Missing fraction counts unavailable values or source labels, including absent basin columns. Known subtotals are not complete inflows.",
        "",
        "## Period aggregate",
        "",
        markdown_table(
            aggregate,
            ["period", "observed_fraction", "calibrated_proxy_fraction", "raw_proxy_fraction", "missing_fraction", "total_inflow_km3"],
        ),
        "",
        f"## {RECENT_PERIOD} basin detail",
        "",
        markdown_table(
            recent,
            [
                "basin_label",
                "observed_months",
                "calibrated_proxy_months",
                "raw_proxy_months",
                "missing_months",
                "total_inflow_km3",
                "share_of_period_total_inflow",
            ],
        ),
        "",
        "## Interpretation guardrail",
        "",
        "Recent river inflow is not directly observed in this table for the main basins; it is mainly calibrated proxy, with Atrek and Emba remaining raw proxy. Use this table beside any river-inflow attribution claim.",
    ]
    INFLOW_SOURCE_COMPOSITION_MD.write_text("\n".join(lines) + "\n")


def validate_components(df: pd.DataFrame, period_summary: pd.DataFrame, old_period: pd.DataFrame) -> pd.DataFrame:
    validate_months(df.index)
    required = [
        "caspian_storage_change_km3",
        "p_sea_km3",
        "e_sea_km3",
        "pe_sea_km3",
        "estimated_river_inflow_km3",
        "inflow_volga_km3_best",
        "estimated_nonvolga_inflow_km3",
        "water_balance_residual_km3",
    ]
    rows = require_columns(df, required).to_dict("records")
    coverage = period_frame(df, "1993-01-01", "2025-12-01").reindex(columns=required)
    absent = int((~np.isfinite(coverage)).sum().sum())
    rows.append({"check": "complete_budget_available", "status": "not_evaluable" if absent else "pass",
                 "value": f"unavailable_component_months={absent}",
                 "notes": "Schema presence and partial arithmetic checks do not establish complete budget availability"})

    def add(check: str, passed: bool, value: str, notes: str) -> None:
        rows.append({"check": check, "status": "pass" if passed else "fail", "value": value, "notes": notes})

    if {"p_sea_km3", "e_sea_km3", "pe_sea_km3"} <= set(df.columns):
        err = (df["pe_sea_km3"] - (df["p_sea_km3"] + df["e_sea_km3"])).abs().max()
        add("sea_pe_identity", bool(err <= 1e-5), f"max_abs_error={err:.6g}", "pe_sea_km3 must equal p+e within CSV rounding tolerance")
        add("era5_evaporation_negative", bool(df["e_sea_km3"].dropna().mean() < 0), f"mean={df['e_sea_km3'].mean():.3f}", "ERA5 evaporation is negative loss")
    inflow_cols = [c for c in ["estimated_river_inflow_km3", "inflow_volga_km3_best", "estimated_nonvolga_inflow_km3"] if c in df.columns]
    if inflow_cols:
        min_inflow = df[inflow_cols].min().min()
        add("river_inflows_nonnegative", bool(min_inflow >= -1e-9), f"min={min_inflow:.6g}", "Available values only; this does not validate missing inflows")

    compare_cols = {
        "storage_change_km3_sum": "storage_change_km3_year",
        "sea_pe_km3_sum": "pe_sea_km3_year",
        "river_inflow_km3_sum": "river_inflow_km3_year",
        "volga_inflow_km3_sum": "volga_inflow_km3_year",
        "nonvolga_inflow_km3_sum": "nonvolga_inflow_km3_year",
        "residual_km3_sum": "residual_km3_year",
    }
    max_err, evaluated, unavailable, invalid = 0.0, 0, 0, 0
    for label, start, end in ATTRIBUTION_PERIODS:
        old = old_period.loc[old_period["period"].eq(label)]
        new = period_summary.loc[period_summary["period"].eq(label)]
        if len(old) != 1 or len(new) != 1:
            invalid += 1
            continue
        old, new = old.iloc[0], new.iloc[0]
        years = len(pd.date_range(start, end, freq="MS"))/12
        if "years" not in new or not np.isfinite(new["years"]) or new["years"] != years:
            invalid += 1
        for old_col, new_col in compare_cols.items():
            if old_col not in old_period.columns or new_col not in period_summary.columns:
                invalid += 1
                continue
            a, b = float(old[old_col]), float(new[new_col])*years
            if np.isnan(a) and np.isnan(b):
                unavailable += 1
            elif not (np.isfinite(a) and np.isfinite(b)):
                invalid += 1
            else:
                evaluated += 1
                max_err = max(max_err, abs(a-b))
    status = ("fail" if invalid or max_err >= 1e-3 else
              "not_evaluable" if unavailable or not evaluated else "pass")
    rows.append({"check": "period_summary_reproduces_builder", "status": status,
                 "value": f"max_abs_error={max_err:.6g}; evaluated={evaluated}; unavailable={unavailable}; invalid={invalid}",
                 "notes": "All declared periods and components required; matching unavailable totals are not numerical validation"})
    validation = pd.DataFrame(rows)
    failed = validation.loc[validation["status"].eq("fail")]
    if not failed.empty:
        raise RuntimeError("Component validation failed:\n" + failed.to_string(index=False))
    return validation


def write_main_cause_summary(period_summary: pd.DataFrame, waterfall: pd.DataFrame) -> pd.DataFrame:
    comparison = f"{BASELINE_PERIOD}_to_{RECENT_PERIOD}"
    recent = waterfall.loc[waterfall["comparison"].eq(comparison)].copy()
    baseline_row = period_summary.loc[period_summary["period"].eq(BASELINE_PERIOD)].iloc[0]
    recent_row = period_summary.loc[period_summary["period"].eq(RECENT_PERIOD)].iloc[0]
    cause_rows = recent.loc[recent["component"].ne("observed_storage")].copy()
    cause_rows["abs_delta_km3_year"] = cause_rows["delta_km3_year"].abs()
    cause_rows = cause_rows.sort_values("abs_delta_km3_year", ascending=False)
    cause_rows.to_csv(MAIN_CAUSE_CSV, index=False, float_format="%.6f")

    observed_delta = float(
        recent.loc[recent["component"].eq("observed_storage"), "delta_km3_year"].iloc[0]
    )
    total_level_change = recent_row["level_change_cm"]
    recent_level_rate = recent_row["level_change_cm_per_year"]
    lines = [
        "# Main Cause Summary",
        "",
        f"Baseline period: `{BASELINE_PERIOD}`. Recent accelerated-decline period: `{RECENT_PERIOD}`.",
        "",
        "## Headline",
        "",
        (
            f"Observed storage change worsened by `{observed_delta:.2f} km3/year` from baseline to recent period. "
            "The Volga proxy indicates reduced river inflow; the atmospheric contribution is unresolved because "
            "independent reanalyses disagree on the sign of the P-E epoch change."
        ),
        "",
        "## Period State",
        "",
        f"- `{BASELINE_PERIOD}` storage change: `{baseline_row['storage_change_km3_year']:.2f} km3/year`.",
        f"- `{RECENT_PERIOD}` storage change: `{recent_row['storage_change_km3_year']:.2f} km3/year`.",
        f"- `{RECENT_PERIOD}` sea P-E: `{recent_row['pe_sea_km3_year']:.2f} km3/year`.",
        (f"- `{RECENT_PERIOD}` total river inflow: `{recent_row['river_inflow_km3_year']:.2f} km3/year`."
         if np.isfinite(recent_row['river_inflow_km3_year']) else
         f"- `{RECENT_PERIOD}` total river inflow: unavailable; missing required basin data."),
        f"- `{RECENT_PERIOD}` Volga inflow: `{recent_row['volga_inflow_km3_year']:.2f} km3/year`.",
        f"- `{RECENT_PERIOD}` level change within period: `{total_level_change:.1f} cm`.",
        f"- `{RECENT_PERIOD}` level decline rate: `{recent_level_rate:.2f} cm/year`.",
        "",
        "## Composite-Budget Accounting Deltas (Not a Causal Ranking)",
        "",
    ]
    scope_notes = {
        "volga_inflow": "mixed observation/proxy composite sensitivity",
        "sea_pe": "ERA5-only accounting delta; cross-product sign unresolved",
        "nonvolga_inflow": "weakly constrained composite reconstruction",
        "residual": "algebraic remainder, not a driver",
    }
    for _, row in cause_rows.iterrows():
        direction = delta_direction(row["delta_km3_year"]).replace("_", " ")
        scope = scope_notes.get(row["component"], "descriptive accounting delta")
        if not np.isfinite(row["delta_km3_year"]):
            lines.append(f"- {row['component_label']}: unavailable; incomplete component data prevent a full-budget estimate.")
            continue
        lines.append(
            f"- {row['component_label']}: `{row['delta_km3_year']:.2f} km3/year` "
            f"({direction}; algebraic share `{row['share_of_observed_delta']:.2f}`; {scope})."
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "The defensible attribution is a proxy-indicated reduction in Volga-dominated river inflow with an "
                "unresolved atmospheric contribution. Non-Volga reconstructions are weakly constrained, and "
                "a full non-Volga total and residual are unavailable when a required basin is missing. The residual "
                "is a net algebraic discrepancy, not a cause or a bound on omitted processes. Human withdrawals and "
                "reservoir capacity remain pressure/context variables rather than quantified monthly drivers."
            ),
        ]
    )
    MAIN_CAUSE_MD.write_text("\n".join(lines) + "\n")
    return cause_rows


def plot_main_cause_waterfall(waterfall: pd.DataFrame) -> None:
    comp = waterfall.loc[waterfall["comparison"].eq(f"{BASELINE_PERIOD}_to_{RECENT_PERIOD}")].copy()
    order = ["observed_storage", "sea_pe", "volga_inflow", "nonvolga_inflow", "residual"]
    comp["order"] = comp["component"].map({k: i for i, k in enumerate(order)})
    comp = comp.sort_values("order")
    colors = ["black" if c == "observed_storage" else ("#D55E00" if v < 0 else "#0072B2") for c, v in zip(comp["component"], comp["delta_km3_year"])]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(comp["component_label"], comp["delta_km3_year"], color=colors, alpha=0.88)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Recent minus baseline [km3/year]")
    ax.set_title("Recent-vs-baseline water-balance component changes")
    ax.tick_params(axis="x", rotation=25)
    for i, (_, row) in enumerate(comp.iterrows()):
        ax.text(i, row["delta_km3_year"], f"{row['delta_km3_year']:.1f}", ha="center", va="bottom" if row["delta_km3_year"] >= 0 else "top")
    savefig(fig, "fig13_main_cause_waterfall")


def plot_era5_sea_components(df: pd.DataFrame) -> None:
    annual = annual_summary(df)
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    axes[0].plot(annual.index, annual["p_sea_km3"], label="Precipitation", color="#56B4E9")
    axes[0].plot(annual.index, annual["e_sea_km3"], label="Evaporation", color="#D55E00")
    axes[0].plot(annual.index, annual["pe_sea_km3"], label="P-E", color="black")
    axes[0].axhline(0, color="black", lw=0.6)
    axes[0].set_ylabel("km3/year")
    axes[0].set_title("ERA5 Caspian Sea atmospheric components")
    axes[0].legend(ncol=3)

    axes[1].plot(annual.index, annual["t2m_sea_c"], label="2m temperature", color="#E69F00")
    if "sst_sea_c" in annual.columns:
        axes[1].plot(annual.index, annual["sst_sea_c"], label="SST", color="#CC79A7")
    axes[1].set_ylabel("degC")
    axes[1].legend()

    axes[2].plot(annual.index, annual["wind_speed_sea_ms"], color="#0072B2")
    axes[2].set_ylabel("m/s")
    axes[2].set_title("Wind speed")

    axes[3].plot(annual.index, annual["caspian_storage_change_km3"], color="black", label="Observed storage change")
    axes[3].plot(annual.index, annual["pe_sea_km3"], color="#D55E00", label="Sea P-E")
    axes[3].set_ylabel("km3/year")
    axes[3].legend()
    savefig(fig, "fig14_era5_sea_components")


def plot_era5_land_basin_runoff_grid(df: pd.DataFrame) -> None:
    annual = annual_summary(df)
    cols = [(key, f"runoff_{key}_km3_proxy") for key in BALANCE_BASIN_KEYS if f"runoff_{key}_km3_proxy" in annual.columns]
    ncols = 2
    nrows = int(math.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, max(4, 3 * nrows)), sharex=True, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (key, col) in zip(axes.ravel(), cols):
        ax.axis("on")
        ax.plot(annual.index, annual[col], color="#009E73", lw=1.2)
        ax.set_title(BASIN_LABELS.get(key, key))
        ax.set_ylabel("Runoff proxy [km3/year]")
    savefig(fig, "fig15_era5_land_basin_runoff_grid")


def plot_hydroclimate_heatmap(slopes: pd.DataFrame) -> None:
    components = ["precipitation", "evapotranspiration", "p_minus_e", "runoff", "snow_depth", "soil_moisture", "temperature"]
    pivot = slopes.loc[slopes["status"].eq("ok")].pivot(index="basin_label", columns="component", values="standardized_slope_per_decade")
    pivot = pivot.reindex(columns=components)
    fig, ax = plt.subplots(figsize=(12, 6))
    data = pivot.to_numpy(dtype=float)
    vmax = np.nanmax(np.abs(data)) if np.isfinite(data).any() else 1.0
    vmax = max(vmax, 0.5)
    im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    fig.colorbar(im, ax=ax, label="Standardized trend per decade")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("ERA5-Land hydroclimate trends by basin")
    for y in range(data.shape[0]):
        for x in range(data.shape[1]):
            val = data[y, x]
            if np.isfinite(val):
                ax.text(x, y, f"{val:.2f}", ha="center", va="center", fontsize=7)
    savefig(fig, "fig16_era5_land_hydroclimate_heatmap")


def plot_river_inflow_breakdown(df: pd.DataFrame) -> None:
    annual = annual_summary(df)
    keys = [key for key in BALANCE_BASIN_KEYS if INFLOW_COLUMNS.get(key) in annual.columns]
    cols = [INFLOW_COLUMNS[key] for key in keys]
    labels = [BASIN_LABELS.get(key, key) for key in keys]
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for col, label in zip(cols, labels):
        axes[0].plot(annual.index, annual[col], lw=1.1, label=label)
    axes[0].set_ylabel("km3/year")
    axes[0].set_title("River inflow components")
    axes[0].legend(ncol=4)

    nonvolga_cols = [INFLOW_COLUMNS[key] for key in BALANCE_BASIN_KEYS if key != "volga"]
    if "inflow_volga_km3_best" in annual.columns:
        axes[1].plot(annual.index, annual["inflow_volga_km3_best"], color="#0072B2", label="Volga")
    if nonvolga_cols:
        total = annual.reindex(columns=nonvolga_cols).sum(axis=1, min_count=len(nonvolga_cols))
        axes[1].plot(annual.index, total, color="#E69F00", label="Non-Volga sum (all 7 basins required)")
        if total.isna().all():
            axes[1].text(0.02, 0.95, "Full non-Volga inflow unavailable: missing basin data", transform=axes[1].transAxes, va="top")
    axes[1].set_ylabel("km3/year")
    axes[1].legend()
    savefig(fig, "fig17_river_inflow_breakdown")


def plot_lag_correlation(lag_corr: pd.DataFrame) -> None:
    ok = lag_corr.loc[lag_corr["status"].eq("ok")].copy()
    pivot = ok.pivot(index="driver", columns="lag_months", values="r")
    fig, ax = plt.subplots(figsize=(10, 6))
    data = pivot.to_numpy(dtype=float)
    im = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    fig.colorbar(im, ax=ax, label="Correlation with storage change")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([int(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Driver lead [months]")
    ax.set_title("Lag correlations of component drivers")
    for y in range(data.shape[0]):
        for x in range(data.shape[1]):
            val = data[y, x]
            if np.isfinite(val):
                ax.text(x, y, f"{val:.2f}", ha="center", va="center", fontsize=8)
    savefig(fig, "fig18_component_lag_correlation")


def plot_diagnostics(df: pd.DataFrame) -> None:
    annual = annual_summary(df)
    baseline = annual.loc["1993":"2002"].mean(numeric_only=True)
    anomaly_cols = [
        "caspian_storage_change_km3",
        "pe_sea_km3",
        "estimated_river_inflow_km3",
        "inflow_volga_km3_best",
        "estimated_nonvolga_inflow_km3",
        "water_balance_residual_km3",
    ]
    anomaly_cols = [c for c in anomaly_cols if c in annual.columns]
    fig, axes = plt.subplots(len(anomaly_cols), 1, figsize=(13, max(6, 2.0 * len(anomaly_cols))), sharex=True)
    if len(anomaly_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, anomaly_cols):
        (annual[col] - baseline[col]).plot(ax=ax, color="#4477AA")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{display_name(col)} anomaly vs {BASELINE_PERIOD}")
        ax.set_ylabel("km3/year")
    savefig(fig, "diag08_annual_component_anomalies", DIAGNOSTIC_DIR)

    corr_cols = [
        "caspian_storage_change_km3",
        "p_sea_km3",
        "e_sea_km3",
        "pe_sea_km3",
        "estimated_river_inflow_km3",
        "inflow_volga_km3_best",
        "estimated_nonvolga_inflow_km3",
        "t2m_sea_c",
        "wind_speed_sea_ms",
        "water_balance_residual_km3",
    ]
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels([display_name(c) for c in corr.columns], rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels([display_name(c) for c in corr.index], fontsize=7)
    ax.set_title("Component correlation matrix")
    savefig(fig, "diag09_component_correlation_matrix", DIAGNOSTIC_DIR)

    rolling_cols = [c for c in anomaly_cols if c in df.columns]
    validate_months(df.index)
    calendar_df = df[rolling_cols].asfreq("MS")
    rolling = calendar_df.rolling(60, min_periods=60).sum() / 5.0
    fig, ax = plt.subplots(figsize=(13, 6))
    for col in rolling_cols:
        ax.plot(rolling.index, rolling[col], label=display_name(col), lw=1.1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("5-year rolling annualized km3/year")
    ax.set_title("Rolling component contributions")
    ax.legend(ncol=2, fontsize=7)
    savefig(fig, "diag10_rolling_5yr_component_contributions", DIAGNOSTIC_DIR)

    completeness_rows = []
    for key in BALANCE_BASIN_KEYS:
        for component, col in (
            ("precipitation", f"p_{key}_cm"),
            ("evapotranspiration", f"e_{key}_cm"),
            ("runoff", f"runoff_{key}_km3_proxy"),
            ("snow", f"snow_depth_{key}_m"),
            ("soil", f"soil_moisture_{key}_total"),
            ("temperature", f"t2m_{key}_c"),
        ):
            completeness_rows.append(
                {
                    "basin": BASIN_LABELS.get(key, key),
                    "component": component,
                    "available_fraction": float(df[col].notna().mean()) if col in df.columns else 0.0,
                }
            )
    completeness = pd.DataFrame(completeness_rows)
    completeness.to_csv(COMPONENT_ANALYSIS_DIR / "basin_component_completeness.csv", index=False, float_format="%.6f")
    pivot = completeness.pivot(index="basin", columns="component", values="available_fraction")
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.to_numpy(dtype=float), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    fig.colorbar(im, ax=ax, label="Available fraction")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Basin component completeness")
    savefig(fig, "diag11_basin_component_completeness", DIAGNOSTIC_DIR)


def main() -> None:
    ensure_output_dirs()
    COMPONENT_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    attr = read_monthly(ATTRIBUTION_DATASET_PATH)
    master = read_monthly(MASTER_DATASET_PATH)
    old_period = pd.read_csv(PERIOD_ATTRIBUTION_PATH)

    period_summary = build_period_component_summary(attr)
    overall_pattern, rolling_decline = build_overall_decline_pattern(attr, period_summary)
    annual = annual_summary(attr)
    waterfall = build_waterfall(period_summary)
    slopes = build_basin_component_slopes(attr)
    lag_corr = build_lag_correlations(attr)
    inflow_source_composition = build_inflow_source_composition(attr)
    validation = validate_components(attr, period_summary, old_period)
    main_causes = write_main_cause_summary(period_summary, waterfall)
    write_overall_pattern_summary(overall_pattern)
    write_inflow_source_composition_summary(inflow_source_composition)
    level_decline = period_summary[
        [
            "period",
            "start",
            "end",
            "months",
            "years",
            "level_change_cm",
            "level_change_cm_per_year",
            "storage_change_km3_year",
        ]
    ].copy()

    annual.to_csv(ANNUAL_COMPONENT_PATH, float_format="%.6f")
    overall_pattern.to_csv(OVERALL_PATTERN_CSV, index=False, float_format="%.6f")
    rolling_decline.to_csv(ROLLING_DECLINE_RATE_PATH, index=False, float_format="%.6f")
    period_summary.to_csv(PERIOD_COMPONENT_PATH, index=False, float_format="%.6f")
    level_decline.to_csv(LEVEL_DECLINE_PATH, index=False, float_format="%.6f")
    waterfall.to_csv(WATERFALL_PATH, index=False, float_format="%.6f")
    slopes.to_csv(BASIN_SLOPES_PATH, index=False, float_format="%.6f")
    lag_corr.to_csv(LAG_CORR_PATH, index=False, float_format="%.6f")
    inflow_source_composition.to_csv(INFLOW_SOURCE_COMPOSITION_CSV, index=False, float_format="%.6f")
    validation.to_csv(VALIDATION_PATH, index=False)

    plot_main_cause_waterfall(waterfall)
    plot_overall_decline_pattern(attr, overall_pattern)
    plot_rolling_decline_rate(rolling_decline, overall_pattern)
    plot_era5_sea_components(attr)
    plot_era5_land_basin_runoff_grid(attr)
    plot_hydroclimate_heatmap(slopes)
    plot_river_inflow_breakdown(attr)
    plot_lag_correlation(lag_corr)
    plot_diagnostics(attr)

    log("=" * 72)
    log("CASPIAN COMPONENT DRIVER ANALYSIS DONE")
    log(f"Main causes: {MAIN_CAUSE_MD}")
    log(f"Overall pattern: {OVERALL_PATTERN_MD}")
    log(f"Component period summary: {PERIOD_COMPONENT_PATH}")
    log(f"Basin slopes: {BASIN_SLOPES_PATH}")
    log(f"Lag correlations: {LAG_CORR_PATH}")
    log(f"Inflow source composition: {INFLOW_SOURCE_COMPOSITION_CSV}")
    log("Top recent-vs-baseline cause deltas:")
    log(main_causes[["component_label", "delta_km3_year", "share_of_observed_delta", "direction"]].to_string(index=False))
    log(f"Master rows inspected for context: {len(master)}")


if __name__ == "__main__":
    main()

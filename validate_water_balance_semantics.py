from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from caspian_budget_integrity import period_frame, source_composition, strict_sum

from caspian_pipeline_config import (
    ATTRIBUTION_DATASET_PATH,
    ATTRIBUTION_PERIODS,
    COMPONENT_ANALYSIS_DIR,
    RUNOFF_CALIBRATION_PATH,
    ensure_output_dirs,
)


OUT_CSV = COMPONENT_ANALYSIS_DIR / "water_balance_semantics_validation.csv"
OUT_MD = COMPONENT_ANALYSIS_DIR / "water_balance_semantics_validation.md"
RAW_PROXY_EXCLUSION_THRESHOLD = 0.8


BASIN_SPECS = (
    ("volga", "Volga", "inflow_volga_km3_best", "inflow_volga_source"),
    ("kura_aras", "Kura/Aras", "inflow_kura_aras_km3_best", "inflow_kura_aras_source"),
    ("ural", "Ural with region", "inflow_ural_km3_best", "inflow_ural_source"),
    ("terek", "Terek", "inflow_terek_km3_best", "inflow_terek_source"),
    ("sulak", "Sulak", "inflow_sulak_km3_best", "inflow_sulak_source"),
    ("sefirdroor", "Sefidrud", "inflow_sefirdroor_km3_best", "inflow_sefirdroor_source"),
    ("atrek", "Atrek", "inflow_atrek_km3_best", "inflow_atrek_source"),
    ("emba", "Emba", "inflow_emba_km3_best", "inflow_emba_source"),
)

SOURCE_LEVELS = ("observed", "calibrated_proxy", "raw_proxy", "missing")


def read_monthly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" not in df.columns:
        raise ValueError(f"{path} has no date column")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def period_slice(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return period_frame(df, start, end)


def period_years(sub: pd.DataFrame) -> float:
    return len(sub) / 12.0 if len(sub) else np.nan


def safe_sum(series: pd.Series) -> float:
    return strict_sum(series)


def safe_mean(series: pd.Series) -> float:
    return float(pd.to_numeric(series, errors="coerce").mean(skipna=True))


def round_or_nan(value: float, digits: int = 6) -> float:
    if value is None or not np.isfinite(value):
        return np.nan
    return round(float(value), digits)


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    if not rows:
        return "_No rows available._"
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        vals = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                value = "" if np.isnan(value) else f"{value:.3f}"
            vals.append(str(value))
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *body])


def build_period_storage_consistency(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    rows = []
    records = []
    for label, start, end in ATTRIBUTION_PERIODS:
        period_start = pd.Timestamp(start)
        period_end = pd.Timestamp(end)
        boundary_start = period_start - pd.offsets.MonthBegin(1)
        sub = period_slice(df, start, end)
        valid_months = int(sub["caspian_storage_change_km3"].notna().sum()) if "caspian_storage_change_km3" in sub else 0
        sum_storage = (
            float(pd.to_numeric(sub["caspian_storage_change_km3"], errors="coerce").sum(min_count=len(sub)))
            if "caspian_storage_change_km3" in sub else np.nan
        )
        if "caspian_volume_km3" in df.columns and {boundary_start, period_end} <= set(df.index):
            endpoint = float(df.loc[period_end, "caspian_volume_km3"] - df.loc[boundary_start, "caspian_volume_km3"])
        else:
            endpoint = np.nan
        diff = sum_storage - endpoint if np.isfinite(sum_storage) and np.isfinite(endpoint) else np.nan
        status = "pass" if np.isfinite(diff) and abs(diff) <= 1e-3 else "review"
        row = {
            "period": label,
            "start": start,
            "end": end,
            "boundary_start": str(boundary_start.date()),
            "valid_storage_months": valid_months,
            "sum_storage_change_km3": sum_storage,
            "endpoint_volume_change_km3": endpoint,
            "difference_km3": diff,
            "status": status,
        }
        rows.append(row)
        records.append({"record_type": "period_storage_consistency", **row})
    return pd.DataFrame(rows), records


def build_annualized_attribution(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    mapping = {
        "storage_change_km3_year": "caspian_storage_change_km3",
        "sea_pe_km3_year": "pe_sea_km3",
        "river_inflow_km3_year": "estimated_river_inflow_km3",
        "volga_inflow_km3_year": "inflow_volga_km3_best",
        "nonvolga_inflow_km3_year": "estimated_nonvolga_inflow_km3",
        "residual_km3_year": "water_balance_residual_km3",
    }
    rows = []
    records = []
    for label, start, end in ATTRIBUTION_PERIODS:
        sub = period_slice(df, start, end)
        years = period_years(sub)
        row = {"period": label, "start": start, "end": end, "years": years}
        for out_col, src_col in mapping.items():
            total = pd.to_numeric(sub[src_col], errors="coerce").sum(min_count=len(sub)) if src_col in sub.columns else np.nan
            row[out_col] = float(total / years) if np.isfinite(total) and years else np.nan
        rows.append(row)
        records.append({"record_type": "annualized_attribution", **row})
    return pd.DataFrame(rows), records


def source_mask(source: pd.Series, label: str) -> pd.Series:
    if label == "missing":
        return source.isna() | source.eq("missing")
    return source.eq(label)


def build_inflow_source_composition(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    composition = source_composition(df, BASIN_SPECS, ATTRIBUTION_PERIODS)
    basin = composition.loc[composition.record_type.eq("basin")].copy()
    aggregate = composition.loc[composition.record_type.eq("aggregate")].copy()
    records = []
    for kind, table in (("basin", basin), ("period", aggregate)):
        for row in table.to_dict("records"):
            row["record_type"] = f"inflow_source_composition_{kind}"
            records.append(row)
    return basin, aggregate, records


def build_calibration_summary() -> tuple[pd.DataFrame, list[dict]]:
    if not RUNOFF_CALIBRATION_PATH.exists():
        row = {
            "basin": "",
            "status": "missing_file",
            "n": np.nan,
            "slope": np.nan,
            "intercept": np.nan,
            "r2": np.nan,
            "first_month": "",
            "last_month": "",
        }
        return pd.DataFrame([row]), [{"record_type": "runoff_calibration_summary", **row}]
    calib = pd.read_csv(RUNOFF_CALIBRATION_PATH)
    keep = ["basin", "status", "n", "slope", "intercept", "r2", "first_month", "last_month"]
    for col in keep:
        if col not in calib.columns:
            calib[col] = np.nan
    out = calib[keep].copy()
    return out, [{"record_type": "runoff_calibration_summary", **row} for row in out.to_dict("records")]


def mostly_raw_proxy_basins(df: pd.DataFrame) -> list[str]:
    excluded = []
    for basin, _, _, source_col in BASIN_SPECS:
        if source_col not in df.columns:
            continue
        src = df[source_col].dropna()
        if src.empty:
            continue
        raw_share = float(src.eq("raw_proxy").mean())
        if raw_share >= RAW_PROXY_EXCLUSION_THRESHOLD:
            excluded.append(basin)
    return excluded


def period_components(df: pd.DataFrame, excluded_basins: set[str] | None = None) -> pd.DataFrame:
    excluded_basins = excluded_basins or set()
    rows = []
    for period, start, end in ATTRIBUTION_PERIODS:
        sub = period_slice(df, start, end)
        years = period_years(sub)
        cols = [col for basin, _, col, _ in BASIN_SPECS if basin not in excluded_basins]
        inflow = sub.reindex(columns=cols).sum(axis=1, min_count=len(cols)) if cols else pd.Series(0.0, index=sub.index)
        # Zero is permissible only for an explicitly excluded scenario component.
        volga = (pd.Series(0.0, index=sub.index) if "volga" in excluded_basins else
                 sub.get("inflow_volga_km3_best", pd.Series(np.nan, index=sub.index)))
        nonvolga = inflow - volga
        residual = pd.to_numeric(sub["caspian_storage_change_km3"], errors="coerce") - (
            pd.to_numeric(sub["pe_sea_km3"], errors="coerce") + inflow
        )
        rows.append(
            {
                "period": period,
                "storage_change_km3_year": safe_sum(sub["caspian_storage_change_km3"]) / years if years else np.nan,
                "sea_pe_km3_year": safe_sum(sub["pe_sea_km3"]) / years if years else np.nan,
                "river_inflow_km3_year": safe_sum(inflow) / years if years else np.nan,
                "volga_inflow_km3_year": safe_sum(volga) / years if years else np.nan,
                "nonvolga_inflow_km3_year": safe_sum(nonvolga) / years if years else np.nan,
                "residual_km3_year": safe_sum(residual) / years if years else np.nan,
            }
        )
    return pd.DataFrame(rows)


def rank_delta(components: pd.DataFrame, reference: str = "1993-2002", target: str = "2018-2025") -> list[tuple[str, float]]:
    comp = components.set_index("period")
    delta = comp.loc[target] - comp.loc[reference]
    values = {
        "sea_pe": float(delta["sea_pe_km3_year"]),
        "volga": float(delta["volga_inflow_km3_year"]),
        "nonvolga": float(delta["nonvolga_inflow_km3_year"]),
        "residual_unclosed_balance": float(delta["residual_km3_year"]),
    }
    finite = sorted(((k, v) for k, v in values.items() if np.isfinite(v)), key=lambda item: abs(item[1]), reverse=True)
    return finite + [(k, v) for k, v in values.items() if not np.isfinite(v)]


def build_raw_proxy_sensitivity(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], list[str]]:
    excluded = mostly_raw_proxy_basins(df)
    baseline = period_components(df)
    sensitivity = period_components(df, set(excluded))
    period_rows = []
    records = []
    for scenario, table in (("baseline", baseline), ("exclude_mostly_raw_proxy_basins", sensitivity)):
        for row in table.to_dict("records"):
            out = {"scenario": scenario, "excluded_basins": ",".join(excluded), **row}
            period_rows.append(out)
            records.append({"record_type": "raw_proxy_exclusion_period", **out})

    delta_rows = []
    for scenario, table in (("baseline", baseline), ("exclude_mostly_raw_proxy_basins", sensitivity)):
        ranking = rank_delta(table)
        for rank, (component, delta) in enumerate(ranking, start=1):
            row = {
                "scenario": scenario,
                "excluded_basins": ",".join(excluded),
                "reference_period": "1993-2002",
                "target_period": "2018-2025",
                "rank": rank if np.isfinite(delta) else np.nan,
                "component": component,
                "delta_km3_year": delta,
            }
            delta_rows.append(row)
            records.append({"record_type": "raw_proxy_exclusion_delta", **row})
    return pd.DataFrame(period_rows), pd.DataFrame(delta_rows), records, excluded


def build_dynamic_vs_refarea_pe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    rows = []
    records = []
    if "pe_sea_km3" not in df.columns or "pe_sea_km3_refarea" not in df.columns:
        row = {"period": "", "status": "missing_pe_sea_km3_refarea"}
        return pd.DataFrame([row]), [{"record_type": "dynamic_vs_refarea_pe", **row}]
    for period, start, end in ATTRIBUTION_PERIODS:
        sub = period_slice(df, start, end)
        years = period_years(sub)
        dynamic = safe_sum(sub["pe_sea_km3"]) / years if years else np.nan
        refarea = safe_sum(sub["pe_sea_km3_refarea"]) / years if years else np.nan
        row = {
            "period": period,
            "dynamic_pe_km3_year": dynamic,
            "refarea_pe_km3_year": refarea,
            "difference_dynamic_minus_refarea_km3_year": dynamic - refarea if np.isfinite(dynamic) and np.isfinite(refarea) else np.nan,
            "status": "ok" if np.isfinite(dynamic) and np.isfinite(refarea) else "incomplete_flux",
        }
        rows.append(row)
        records.append({"record_type": "dynamic_vs_refarea_pe", **row})
    return pd.DataFrame(rows), records


def write_markdown(
    storage: pd.DataFrame,
    annualized: pd.DataFrame,
    basin_comp: pd.DataFrame,
    aggregate_comp: pd.DataFrame,
    calibration: pd.DataFrame,
    sensitivity_period: pd.DataFrame,
    sensitivity_delta: pd.DataFrame,
    excluded: list[str],
    pe_compare: pd.DataFrame,
) -> None:
    storage_rows = storage.copy()
    annual_rows = annualized.copy()
    agg_rows = aggregate_comp.copy()
    pe_rows = pe_compare.copy()
    delta_rows = sensitivity_delta.copy()
    recent_basin = basin_comp.loc[basin_comp["period"].eq("2018-2025")].copy()

    main_findings = [
        "# Water-Balance Semantics Validation",
        "",
        "## Main robustness findings",
        "",
    ]
    review_count = int(storage_rows["status"].eq("review").sum()) if "status" in storage_rows else 0
    main_findings.append(
        f"- Period storage consistency check produced `{review_count}` review flags after aligning each January-December dS sum with its previous-December to current-December volume endpoints."
    )
    if excluded:
        main_findings.append(
            f"- Basins classified as mostly/raw-proxy-only at threshold `{RAW_PROXY_EXCLUSION_THRESHOLD:.2f}`: `{', '.join(excluded)}`."
        )
    else:
        main_findings.append("- No mostly/raw-proxy-only basins were identified by the current threshold.")

    base_rank = delta_rows.loc[delta_rows["scenario"].eq("baseline"), ["rank", "component", "delta_km3_year"]].to_dict("records")
    sens_rank = delta_rows.loc[
        delta_rows["scenario"].eq("exclude_mostly_raw_proxy_basins"), ["rank", "component", "delta_km3_year"]
    ].to_dict("records")
    if base_rank and sens_rank:
        changed = [r["component"] for r in base_rank] != [r["component"] for r in sens_rank]
        main_findings.append(
            "- Excluding mostly/raw-proxy-only basins "
            + ("changed" if changed else "did not change")
            + " the ordering of available accounting magnitudes (not a causal ranking); unavailable components are unranked."
        )
    recent_pe = pe_rows.loc[pe_rows.get("period", pd.Series(dtype=str)).eq("2018-2025")]
    if not recent_pe.empty and "difference_dynamic_minus_refarea_km3_year" in recent_pe:
        diff = float(recent_pe["difference_dynamic_minus_refarea_km3_year"].iloc[0])
        main_findings.append(f"- Dynamic-area P-E differs from reference-area P-E by `{diff:.2f} km3/year` in 2018-2025.")
    main_findings.append(
        "- Residual is reported as `Residual / unclosed balance`; it is not treated as an independent physical cause."
    )

    lines = main_findings + [
        "",
        "## Period storage consistency",
        "",
        "This is an algebraic telescoping check: each January-December `sum(caspian_storage_change_km3)` is compared with `volume[current December] - volume[previous December]`. Volumes derive from monthly mean levels, not observed month-end states; passing does not establish exact calendar-flux alignment or physical closure.",
        "",
        markdown_table(
            storage_rows.to_dict("records"),
            ["period", "boundary_start", "end", "valid_storage_months", "sum_storage_change_km3", "endpoint_volume_change_km3", "difference_km3", "status"],
        ),
        "",
        "## Annualized attribution table",
        "",
        markdown_table(
            annual_rows.to_dict("records"),
            [
                "period",
                "storage_change_km3_year",
                "sea_pe_km3_year",
                "river_inflow_km3_year",
                "volga_inflow_km3_year",
                "nonvolga_inflow_km3_year",
                "residual_km3_year",
            ],
        ),
        "",
        "## River inflow source composition by period",
        "",
        "Full-budget observed/calibrated/raw fractions require complete values and classified sources. Missing fraction counts every expected basin-month with unavailable value or source, including absent basin columns. Known subtotals are not full inflow totals.",
        "",
        markdown_table(
            agg_rows.to_dict("records"),
            ["period", "observed_fraction", "calibrated_proxy_fraction", "raw_proxy_fraction", "missing_fraction", "total_inflow_km3"],
        ),
        "",
        "## 2018-2025 basin source composition",
        "",
        markdown_table(
            recent_basin.to_dict("records"),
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
        "## Runoff calibration summary",
        "",
        markdown_table(
            calibration.to_dict("records"),
            ["basin", "status", "n", "slope", "intercept", "r2", "first_month", "last_month"],
        ),
        "",
        "## Sensitivity: excluding mostly/raw-proxy-only basins",
        "",
        markdown_table(
            delta_rows.to_dict("records"),
            ["scenario", "rank", "component", "delta_km3_year", "excluded_basins"],
        ),
        "",
        "## Dynamic-area P-E vs reference-area P-E",
        "",
        markdown_table(
            pe_rows.to_dict("records"),
            ["period", "dynamic_pe_km3_year", "refarea_pe_km3_year", "difference_dynamic_minus_refarea_km3_year", "status"],
        ),
        "",
    ]
    OUT_MD.write_text("\n".join(lines))


def main() -> None:
    ensure_output_dirs()
    COMPONENT_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df = read_monthly(ATTRIBUTION_DATASET_PATH)

    storage, storage_records = build_period_storage_consistency(df)
    annualized, annual_records = build_annualized_attribution(df)
    basin_comp, aggregate_comp, source_records = build_inflow_source_composition(df)
    calibration, calibration_records = build_calibration_summary()
    sensitivity_period, sensitivity_delta, sensitivity_records, excluded = build_raw_proxy_sensitivity(df)
    pe_compare, pe_records = build_dynamic_vs_refarea_pe(df)

    records = [
        *storage_records,
        *annual_records,
        *source_records,
        *calibration_records,
        *sensitivity_records,
        *pe_records,
    ]
    out = pd.DataFrame(records)
    out.to_csv(OUT_CSV, index=False, float_format="%.6f")
    write_markdown(
        storage,
        annualized,
        basin_comp,
        aggregate_comp,
        calibration,
        sensitivity_period,
        sensitivity_delta,
        excluded,
        pe_compare,
    )
    print(f"Saved validation CSV: {OUT_CSV}")
    print(f"Saved validation summary: {OUT_MD}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from caspian_budget_integrity import (
    INFLOW_COLUMNS, REQUIRED_BUDGET_COLUMNS, fill_isolated_monthly_gaps,
    period_frame, strict_sum, validate_months,
)

from caspian_pipeline_config import (
    ATTRIBUTION_DATASET_PATH,
    ATTRIBUTION_END,
    ATTRIBUTION_PERIODS,
    ATTRIBUTION_START,
    BALANCE_BASIN_KEYS,
    BASINS,
    GRACE_END,
    GRACE_ML_DATASET_PATH,
    GRACE_START,
    GRDC_STATIONS,
    LAG_MONTHS,
    MASTER_DATASET_PATH,
    MASTER_END,
    MASTER_START,
    MISSINGNESS_REPORT_PATH,
    OUT_DIR,
    PATHS,
    PERIOD_ATTRIBUTION_PATH,
    PIPELINE_MANIFEST_PATH,
    PIPELINE_QC_PATH,
    ROLL_WINDOWS,
    RUNOFF_CALIBRATION_PATH,
    SOURCE_LAYER_DIR,
    ensure_output_dirs,
)


try:
    import geopandas as gpd
    from shapely import contains_xy
    from shapely.ops import unary_union
except Exception as exc:  # pragma: no cover - clearer runtime failure for wrong envs
    raise RuntimeError(
        "This pipeline needs geopandas/shapely. Run it in the project `ds` conda env, "
        "for example: conda run --no-capture-output -n ds python build_caspian_optimized_pipeline.py"
    ) from exc


SECONDS_PER_DAY = 86400.0
EARTH_RADIUS_KM = 6371.0088


def log(message: str) -> None:
    print(message, flush=True)


def month_index(start: str = MASTER_START, end: str = MASTER_END) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="MS")


def month_start(values) -> pd.DatetimeIndex:
    return pd.to_datetime(pd.DatetimeIndex(pd.to_datetime(values)).to_period("M").to_timestamp())


def read_monthly_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = next((c for c in ("date", "time", "month", "datetime") if c in df.columns), None)
    if date_col is None:
        raise ValueError(f"{path} has no supported monthly date column")
    df[date_col] = month_start(df[date_col])
    df = df.set_index(date_col).sort_index()
    if df.index.has_duplicates:
        numeric = df.select_dtypes(include=[np.number]).columns
        non_numeric = [c for c in df.columns if c not in numeric]
        grouped_num = df[numeric].groupby(level=0).mean()
        grouped_other = df[non_numeric].groupby(level=0).first() if non_numeric else pd.DataFrame(index=grouped_num.index)
        df = grouped_num.join(grouped_other, how="left")
    return df.asfreq("MS")


def write_layer(df: pd.DataFrame, filename: str) -> Path:
    SOURCE_LAYER_DIR.mkdir(parents=True, exist_ok=True)
    path = SOURCE_LAYER_DIR / filename
    out = df.copy()
    out.index.name = "date"
    out.to_csv(path, float_format="%.6f")
    return path


def slugify(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(value).lower()).strip("_")


def read_geometry(path: Path):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    try:
        return gdf.geometry.union_all()
    except AttributeError:
        return unary_union(gdf.geometry.values)


def basin_area_km2(path: Path) -> float:
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    area = gdf.to_crs("EPSG:6933").geometry.area.sum() / 1e6
    return float(area)


def positive_numeric(series: pd.Series) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    return out.where(out > 0.0)


def m3s_to_km3_month(series: pd.Series) -> pd.Series:
    idx = pd.DatetimeIndex(series.index)
    return series.astype(float) * (idx.days_in_month.astype(float) * SECONDS_PER_DAY) / 1e9


def cm_over_km2_to_km3(cm: pd.Series, area_km2: float) -> pd.Series:
    return cm.astype(float) * float(area_km2) * 1e-5


def mm_over_km2_to_km3(mm: pd.Series, area_km2: float) -> pd.Series:
    return mm.astype(float) * float(area_km2) * 1e-6


def complete_component_sum(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """A total is unavailable if any required component/column is unavailable."""
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("Require distinct named components")
    return df.reindex(columns=columns).sum(axis=1, min_count=len(columns))


def source_manifest_row(source: str, status: str, path: Path | str, df: pd.DataFrame | None, notes: str) -> dict:
    if df is None or df.empty:
        rows = 0
        start = ""
        end = ""
        columns = ""
    else:
        rows = len(df)
        start = str(df.index.min().date()) if isinstance(df.index, pd.DatetimeIndex) else ""
        end = str(df.index.max().date()) if isinstance(df.index, pd.DatetimeIndex) else ""
        columns = "|".join(map(str, df.columns))
    return {
        "source": source,
        "status": status,
        "path": str(path),
        "rows": rows,
        "date_start": start,
        "date_end": end,
        "columns_loaded": columns,
        "notes": notes,
    }


def load_csv_source(path: Path, source: str, manifest_rows: list[dict], rename: dict[str, str] | None = None) -> pd.DataFrame:
    if not path.exists():
        manifest_rows.append(source_manifest_row(source, "missing", path, None, "file not found"))
        return pd.DataFrame(index=month_index())
    df = read_monthly_csv(path)
    if rename:
        df = df.rename(columns=rename)
    manifest_rows.append(source_manifest_row(source, "loaded", path.relative_to(OUT_DIR.parent), df, "monthly CSV"))
    return df


def compute_gebco_hypsometry(manifest_rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    level_path = PATHS["altimetry"]
    gebco_path = PATHS["gebco"]
    polygon_path = PATHS["caspian_polygon"]
    if not (level_path.exists() and gebco_path.exists() and polygon_path.exists()):
        manifest_rows.append(
            source_manifest_row(
                "gebco_hypsometry",
                "missing",
                gebco_path,
                None,
                "requires altimetry, GEBCO NetCDF, and Caspian polygon",
            )
        )
        empty = pd.DataFrame(index=month_index())
        return empty, pd.DataFrame(), np.nan

    log("[GEBCO] computing Caspian hypsometry under polygon mask")
    levels = read_monthly_csv(level_path)[["caspian_level_cm"]]
    # Only isolated interior single-month gaps are interpolated. This is an
    # assumption about a missing observation, not evidence of physical closure.
    n_gap = int(levels["caspian_level_cm"].isna().sum())
    levels["caspian_level_cm"] = fill_isolated_monthly_gaps(levels["caspian_level_cm"])
    n_filled = n_gap - int(levels["caspian_level_cm"].isna().sum())
    if n_filled:
        log(f"[GEBCO] filled {n_filled} isolated single-month altimetry gap(s) by linear interpolation")
    levels = levels.dropna(subset=["caspian_level_cm"])
    ds = xr.open_dataset(gebco_path)
    elev = ds["elevation"].values.astype("float64")
    lats = ds["lat"].values.astype("float64")
    lons = ds["lon"].values.astype("float64")
    ds.close()

    geom = read_geometry(polygon_path)
    mask = np.zeros(elev.shape, dtype=bool)
    for j, lat in enumerate(lats):
        mask[j, :] = contains_xy(geom, lons, np.full(len(lons), lat, dtype=float))

    dlat = float(np.nanmedian(np.abs(np.diff(lats))))
    dlon = float(np.nanmedian(np.abs(np.diff(lons))))
    area_by_lat = (
        EARTH_RADIUS_KM**2
        * np.deg2rad(dlat)
        * np.deg2rad(dlon)
        * np.cos(np.deg2rad(lats))
    )
    area_grid = np.repeat(area_by_lat[:, None], len(lons), axis=1)
    z = elev[mask]
    area = area_grid[mask]
    valid = np.isfinite(z) & np.isfinite(area) & (area > 0)
    z = z[valid]
    area = area[valid]
    order = np.argsort(z)
    z_sorted = z[order]
    area_sorted = area[order]
    cum_area = np.cumsum(area_sorted)
    cum_elev_area = np.cumsum(z_sorted * area_sorted)

    def area_volume_at(level_m: float) -> tuple[float, float, float]:
        n = int(np.searchsorted(z_sorted, level_m, side="right"))
        if n <= 0:
            return 0.0, 0.0, 0.0
        a = float(cum_area[n - 1])
        v = float((level_m * cum_area[n - 1] - cum_elev_area[n - 1]) * 0.001)
        return a, v, a * 1e-5

    monthly_rows = []
    for date, row in levels.iterrows():
        level_m = float(row["caspian_level_cm"]) / 100.0
        area_km2, volume_km3, km3_per_cm = area_volume_at(level_m)
        monthly_rows.append(
            {
                "date": date,
                "caspian_level_m": level_m,
                "caspian_area_km2": area_km2,
                "caspian_volume_km3": volume_km3,
                "level_to_volume_km3_per_cm": km3_per_cm,
            }
        )
    monthly = pd.DataFrame(monthly_rows).set_index("date").sort_index().asfreq("MS")
    monthly["caspian_storage_change_km3"] = monthly["caspian_volume_km3"].diff()

    ref_level = float(levels["caspian_level_cm"].median()) / 100.0
    ref_area_km2, _, _ = area_volume_at(ref_level)
    monthly["caspian_area_ref_km2"] = ref_area_km2

    curve_levels = np.arange(-35.0, -19.95, 0.05)
    curve_rows = []
    for level_m in curve_levels:
        area_km2, volume_km3, km3_per_cm = area_volume_at(float(level_m))
        curve_rows.append(
            {
                "level_m": level_m,
                "area_km2": area_km2,
                "volume_km3": volume_km3,
                "level_to_volume_km3_per_cm": km3_per_cm,
            }
        )
    curve = pd.DataFrame(curve_rows)

    monthly_path = write_layer(monthly, "gebco_caspian_hypsometry_monthly.csv")
    curve_path = SOURCE_LAYER_DIR / "gebco_caspian_hypsometry_curve.csv"
    curve.to_csv(curve_path, index=False, float_format="%.6f")
    manifest_rows.append(
        source_manifest_row(
            "gebco_hypsometry",
            "loaded",
            monthly_path.relative_to(OUT_DIR.parent),
            monthly,
            f"polygon-masked GEBCO; ref_area={ref_area_km2:.1f} km2; curve={curve_path.relative_to(OUT_DIR.parent)}",
        )
    )
    return monthly, curve, ref_area_km2


def compose_grdc_calibration_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep a fixed gauge/support in each target; never sum a missing tributary.

    The historical ``ural_best`` alias now means Kushum only. Orenburg remains
    available as a separate upstream series, not an unadjusted gap fill.
    Sefidrud is unavailable unless both named tributaries are observed.
    """
    out = frame.copy()
    for unit in ("km3_month", "m3s"):
        out[f"grdc_ural_best_{unit}"] = out.get(
            f"grdc_ural_kushum_{unit}", pd.Series(np.nan, index=out.index))
        cols = [f"grdc_sefirdrud_{key}_{unit}"
                for key in ("shahrud_looshan", "qezel_owzan_gilvan")]
        out[f"grdc_sefirdrud_component_sum_{unit}"] = complete_component_sum(out, cols)
    return out


def extract_grdc_targets(manifest_rows: list[dict]) -> pd.DataFrame:
    path = PATHS["grdc_large"]
    if not path.exists():
        manifest_rows.append(source_manifest_row("grdc_caspian_targets", "missing", path, None, "GRDC export missing"))
        return pd.DataFrame(index=month_index())

    log("[GRDC] extracting target stations and monthly km3 conversions")
    ds = xr.open_dataset(path)
    ids = set(int(x) for x in ds["id"].values)
    frames: list[pd.DataFrame] = []
    meta_rows: list[dict] = []
    for spec in GRDC_STATIONS:
        if spec.grdc_id not in ids:
            meta_rows.append({**spec.__dict__, "status": "missing"})
            continue
        s = ds["runoff_mean"].sel(id=spec.grdc_id).to_pandas().astype(float).replace(-999.0, np.nan)
        s.index = month_start(s.index)
        s = s.sort_index().asfreq("MS")
        frame = pd.DataFrame(
            {
                f"grdc_{spec.key}_m3s": s,
                f"grdc_{spec.key}_km3_month": m3s_to_km3_month(s),
            }
        )
        frames.append(frame)
        meta_rows.append(
            {
                **spec.__dict__,
                "status": "loaded",
                "valid_months": int(s.notna().sum()),
                "first_valid_month": str(s.dropna().index.min().date()) if s.notna().any() else "",
                "last_valid_month": str(s.dropna().index.max().date()) if s.notna().any() else "",
            }
        )
    ds.close()

    if frames:
        out = pd.concat(frames, axis=1).sort_index()
    else:
        out = pd.DataFrame(index=month_index())

    out = compose_grdc_calibration_targets(out)

    partial_cols = [
        c
        for c in (
            "grdc_kura_aras_surra_km3_month",
            "grdc_ural_best_km3_month",
            "grdc_terek_vladikavkaz_km3_month",
            "grdc_sulak_kazikumukhskoye_koysu_km3_month",
            "grdc_sefirdrud_component_sum_km3_month",
        )
        if c in out.columns
    ]
    if partial_cols:
        out["grdc_nonvolga_observed_total_partial_km3_month"] = out[partial_cols].sum(axis=1, min_count=1)

    layer_path = write_layer(out, "grdc_caspian_target_stations_monthly.csv")
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(SOURCE_LAYER_DIR / "grdc_caspian_target_station_metadata.csv", index=False)
    manifest_rows.append(
        source_manifest_row(
            "grdc_caspian_targets",
            "loaded",
            layer_path.relative_to(OUT_DIR.parent),
            out,
            "target Caspian observed discharge stations; non-Volga is partial by design",
        )
    )
    return out


def gldas_accumulated_runoff_mm_month(raw: pd.DataFrame) -> pd.Series:
    """GLDAS-2 Noah monthly-mean 3-hour accumulations -> monthly mm.

    NASA README_GLDAS2 section 3.5: Qs_acc and Qsb_acc retain kg/m2 per
    3-hour interval in monthly mean products. One kg/m2 water equals one mm.
    Missing either component must not produce an apparently complete total.
    https://docserver.gesdisc.eosdis.nasa.gov/public/project/hydrology/README_GLDAS2.pdf
    """
    idx = pd.DatetimeIndex(raw.index)
    if idx.hasnans or not idx.is_monotonic_increasing or idx.to_period("M").duplicated().any():
        raise ValueError("GLDAS requires sorted, unique calendar months")
    parts = raw.reindex(columns=["Qs_acc", "Qsb_acc"]).apply(pd.to_numeric, errors="raise")
    values = parts.to_numpy(float)
    if np.isinf(values).any() or (values[np.isfinite(values)] < 0).any():
        raise ValueError("GLDAS runoff must be nonnegative or missing")
    return (parts.sum(axis=1, min_count=2) * (8.0 * idx.days_in_month)).rename(
        "gldas_volga_runoff_mm_month")


def standardize_gldas(manifest_rows: list[dict]) -> pd.DataFrame:
    path = PATHS["gldas_volga"]
    if not path.exists():
        manifest_rows.append(source_manifest_row("gldas_volga_standardized", "missing", path, None, "GLDAS CSV missing"))
        return pd.DataFrame(index=month_index())
    raw = read_monthly_csv(path)
    idx = pd.DatetimeIndex(raw.index)
    seconds = idx.days_in_month.astype(float) * SECONDS_PER_DAY
    out = raw.copy()
    if "Rainf_f_tavg" in out.columns:
        out["gldas_volga_rain_mm_month"] = pd.to_numeric(out["Rainf_f_tavg"], errors="coerce") * seconds
    if "Snowf_tavg" in out.columns:
        out["gldas_volga_snow_mm_month"] = pd.to_numeric(out["Snowf_tavg"], errors="coerce") * seconds
    if "Evap_tavg" in out.columns:
        out["gldas_volga_evap_mm_month"] = pd.to_numeric(out["Evap_tavg"], errors="coerce") * seconds
    runoff_parts = [c for c in ("Qs_acc", "Qsb_acc") if c in out.columns]
    if runoff_parts:
        out["gldas_volga_runoff_mm_month"] = gldas_accumulated_runoff_mm_month(raw)
    soil_parts = [
        c
        for c in (
            "SoilMoi0_10cm_inst",
            "SoilMoi10_40cm_inst",
            "SoilMoi40_100cm_inst",
            "SoilMoi100_200cm_inst",
        )
        if c in out.columns
    ]
    if soil_parts:
        out["gldas_volga_soil_moisture_total_mm"] = complete_component_sum(out, [
            "SoilMoi0_10cm_inst", "SoilMoi10_40cm_inst", "SoilMoi40_100cm_inst", "SoilMoi100_200cm_inst",
        ])
    if "SWE_inst" in out.columns:
        out["gldas_volga_swe_mm"] = out["SWE_inst"]

    layer_path = write_layer(out, "gldas_volga_standardized_monthly.csv")
    manifest_rows.append(
        source_manifest_row(
            "gldas_volga_standardized",
            "loaded",
            layer_path.relative_to(OUT_DIR.parent),
            out,
            "raw GLDAS plus monthly units; Qs_acc+Qsb_acc multiplied by 8*days; both required",
        )
    )
    return out


def build_aquastat_monthly(manifest_rows: list[dict]) -> pd.DataFrame:
    path = PATHS["aquastat"]
    if not path.exists():
        manifest_rows.append(source_manifest_row("aquastat_caspian_countries", "missing", path, None, "AQUASTAT extract missing"))
        return pd.DataFrame(index=month_index())

    raw = pd.read_csv(path)
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    raw["year"] = pd.to_numeric(raw["year"], errors="coerce").astype("Int64")
    code_to_name = {
        4197: ("dam_capacity", "km3"),
        4250: ("agricultural_water_withdrawal", "km3_year"),
        4251: ("municipal_water_withdrawal", "km3_year"),
        4252: ("industrial_water_withdrawal", "km3_year"),
        4253: ("total_water_withdrawal", "km3_year"),
        4261: ("fresh_surface_water_withdrawal", "km3_year"),
        4262: ("fresh_groundwater_withdrawal", "km3_year"),
        4263: ("total_freshwater_withdrawal", "km3_year"),
        4313: ("irrigation_area", "1000ha"),
    }
    rows = []
    for (year, code), grp in raw.dropna(subset=["year"]).groupby(["year", "variable_code"]):
        code = int(code)
        if code not in code_to_name:
            continue
        label, unit = code_to_name[code]
        rows.append(
            {
                "year": int(year),
                f"aquastat_caspian_countries_{label}_{unit}": float(grp["value"].sum(skipna=True)),
                f"aquastat_caspian_countries_{label}_country_count": int(grp["value"].notna().sum()),
            }
        )
    annual = pd.DataFrame(rows)
    if annual.empty:
        out = pd.DataFrame(index=month_index())
    else:
        annual = annual.groupby("year").first().sort_index()
        out = pd.DataFrame(index=month_index())
        out["year"] = out.index.year
        out = out.join(annual, on="year").drop(columns=["year"])
        for col in list(out.columns):
            if col.endswith("_km3_year"):
                out[col.replace("_km3_year", "_km3_month_equiv")] = out[col] / 12.0
        out["aquastat_country_level_proxy_flag"] = out.filter(like="aquastat_").notna().any(axis=1).astype(int)

    layer_path = write_layer(out, "aquastat_caspian_countries_monthly.csv")
    manifest_rows.append(
        source_manifest_row(
            "aquastat_caspian_countries",
            "loaded",
            layer_path.relative_to(OUT_DIR.parent),
            out,
            "annual country-level water-use variables repeated monthly without interpolation",
        )
    )
    return out


def truthy_count(series: pd.Series) -> int:
    if series.empty:
        return 0
    s = series.astype(str).str.lower().str.strip()
    return int((series.notna() & ~s.isin({"", "none", "nan", "no", "0", "-99"})).sum())


def subset_intersects(gdf: gpd.GeoDataFrame, geom):
    if gdf.empty:
        return gdf
    try:
        idx = gdf.sindex.query(geom, predicate="intersects")
        return gdf.iloc[idx].copy()
    except Exception:
        return gdf[gdf.intersects(geom)].copy()


def reservoir_aggregate(prefix: str, barriers: gpd.GeoDataFrame, reservoirs: gpd.GeoDataFrame) -> dict:
    cap = positive_numeric(reservoirs.get("CAP_MCM", pd.Series(dtype=float))) / 1000.0
    area = positive_numeric(reservoirs.get("AREA_SKM", pd.Series(dtype=float)))
    row = {
        f"reservoir_{prefix}_dam_count_total": int(len(barriers)),
        f"reservoir_{prefix}_reservoir_count_total": int(len(reservoirs)),
        f"reservoir_{prefix}_capacity_km3_total": float(cap.sum(skipna=True)) if len(cap) else 0.0,
        f"reservoir_{prefix}_area_km2_total": float(area.sum(skipna=True)) if len(area) else 0.0,
    }
    for col, out_name in (
        ("USE_IRRI", "irrigation"),
        ("USE_ELEC", "hydropower"),
        ("USE_SUPP", "water_supply"),
        ("USE_FCON", "flood_control"),
    ):
        row[f"reservoir_{prefix}_{out_name}_dam_count"] = truthy_count(barriers[col]) if col in barriers.columns else 0
    return row


def build_reservoir_features(manifest_rows: list[dict]) -> pd.DataFrame:
    barrier_path = PATHS["gdw_barriers"]
    reservoir_path = PATHS["gdw_reservoirs"]
    if not (barrier_path.exists() and reservoir_path.exists()):
        manifest_rows.append(
            source_manifest_row("gdw_grand_reservoirs", "missing", barrier_path, None, "GDW/GRanD shapefiles missing")
        )
        return pd.DataFrame(index=month_index())

    log("[GDW] intersecting reservoirs/dams with Caspian basin polygons")
    barriers = gpd.read_file(barrier_path)
    reservoirs = gpd.read_file(reservoir_path)
    for gdf in (barriers, reservoirs):
        if gdf.crs is None:
            gdf.set_crs("EPSG:4326", inplace=True)
        else:
            gdf.to_crs("EPSG:4326", inplace=True)

    basin_geoms = {spec.key: read_geometry(spec.path) for spec in BASINS if spec.path.exists()}
    caspian_union = unary_union(list(basin_geoms.values()))
    region_geoms = {"caspian_basin": caspian_union, **basin_geoms}

    idx = month_index()
    monthly_cols: dict[str, list[float] | float | int] = {}
    aggregate_rows = []
    years = idx.year
    for region_key, geom in region_geoms.items():
        b_sub = subset_intersects(barriers, geom)
        r_sub = subset_intersects(reservoirs, geom)
        static = reservoir_aggregate(region_key, b_sub, r_sub)
        aggregate_rows.append({"region": region_key, **static})
        for col, value in static.items():
            monthly_cols[col] = value

        cap = positive_numeric(r_sub.get("CAP_MCM", pd.Series(dtype=float))) / 1000.0
        year_dam = pd.to_numeric(r_sub.get("YEAR_DAM", pd.Series(dtype=float)), errors="coerce")
        valid = cap.notna() & year_dam.notna() & (year_dam > 0)
        cap_valid = cap[valid]
        year_valid = year_dam[valid]
        monthly_cols[f"reservoir_{region_key}_capacity_km3_cumulative"] = [
            float(cap_valid[year_valid <= year].sum(skipna=True)) for year in years
        ]
        monthly_cols[f"reservoir_{region_key}_reservoir_count_cumulative"] = [
            int((year_valid <= year).sum()) for year in years
        ]

    monthly = pd.DataFrame(monthly_cols, index=idx)
    agg = pd.DataFrame(aggregate_rows)
    agg.to_csv(SOURCE_LAYER_DIR / "gdw_grand_reservoir_basin_aggregates.csv", index=False)
    layer_path = write_layer(monthly, "gdw_grand_reservoir_features_monthly.csv")
    manifest_rows.append(
        source_manifest_row(
            "gdw_grand_reservoirs",
            "loaded",
            layer_path.relative_to(OUT_DIR.parent),
            monthly,
            "static and cumulative reservoir/dam features from GDW/GRanD basin intersections",
        )
    )
    return monthly


def derive_common_physical_features(df: pd.DataFrame, ref_area_km2: float, basin_areas: dict[str, float]) -> pd.DataFrame:
    out = df.copy()
    if {"u10_sea_ms", "v10_sea_ms"} <= set(out.columns):
        out["wind_speed_sea_ms"] = np.sqrt(out["u10_sea_ms"] ** 2 + out["v10_sea_ms"] ** 2)
    if {"p_sea_cm", "e_sea_cm"} <= set(out.columns):
        out["pe_sea_cm"] = out["p_sea_cm"] + out["e_sea_cm"]

    for key, area_km2 in basin_areas.items():
        p_col = f"p_{key}_cm"
        e_col = f"e_{key}_cm"
        if {p_col, e_col} <= set(out.columns):
            out[f"pe_{key}_cm"] = out[p_col] + out[e_col]
            out[f"p_{key}_km3_proxy"] = cm_over_km2_to_km3(out[p_col], area_km2)
            out[f"e_{key}_km3_proxy"] = cm_over_km2_to_km3(out[e_col], area_km2)
            out[f"pe_{key}_km3_proxy"] = cm_over_km2_to_km3(out[f"pe_{key}_cm"], area_km2)

        sro = f"surface_runoff_{key}_mm"
        ssro = f"subsurface_runoff_{key}_mm"
        runoff = f"runoff_{key}_mm"
        if {sro, ssro} & set(out.columns):
            out[runoff] = out.reindex(columns=[sro, ssro]).sum(axis=1, min_count=2)
        if runoff in out.columns:
            out[f"runoff_{key}_km3_proxy"] = mm_over_km2_to_km3(out[runoff], area_km2)

        soil_cols = [f"soil_moisture_{key}_l{i}" for i in (1, 2, 3, 4)]
        if set(soil_cols) & set(out.columns):
            # Legacy unweighted four-layer index, not depth-integrated storage.
            out[f"soil_moisture_{key}_total"] = out.reindex(columns=soil_cols).sum(axis=1, min_count=4)

    area_dynamic = out["caspian_area_km2"] if "caspian_area_km2" in out.columns else pd.Series(np.nan, index=out.index)
    if np.isfinite(ref_area_km2):
        out["caspian_area_ref_km2"] = out.get("caspian_area_ref_km2", ref_area_km2)
    for src_col, out_col in (("p_sea_cm", "p_sea_km3"), ("e_sea_cm", "e_sea_km3"), ("pe_sea_cm", "pe_sea_km3")):
        if src_col in out.columns:
            out[out_col] = out[src_col].astype(float) * area_dynamic.astype(float) * 1e-5
            if np.isfinite(ref_area_km2):
                out[f"{out_col}_refarea"] = out[src_col].astype(float) * ref_area_km2 * 1e-5
    return out


def fit_proxy_calibration(
    df: pd.DataFrame,
    basin: str,
    observed_col: str,
    proxy_col: str,
    min_n: int = 24,
) -> tuple[pd.Series, dict]:
    pair = df[[observed_col, proxy_col]].dropna()
    if len(pair) < min_n or pair[proxy_col].std() == 0:
        return pd.Series(np.nan, index=df.index), {
            "basin": basin,
            "observed_col": observed_col,
            "proxy_col": proxy_col,
            "status": "insufficient_overlap",
            "n": len(pair),
            "slope": np.nan,
            "intercept": np.nan,
            "r2": np.nan,
            "first_month": "",
            "last_month": "",
        }
    x = pair[proxy_col].to_numpy(dtype=float)
    y = pair[observed_col].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    pred_overlap = intercept + slope * x
    ss_res = float(np.sum((y - pred_overlap) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = np.nan if ss_tot == 0 else 1.0 - ss_res / ss_tot
    pred = intercept + slope * df[proxy_col].astype(float)
    pred = pred.clip(lower=0.0)
    return pred, {
        "basin": basin,
        "observed_col": observed_col,
        "proxy_col": proxy_col,
        "status": "fitted",
        "n": len(pair),
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "first_month": str(pair.index.min().date()),
        "last_month": str(pair.index.max().date()),
    }


def add_inflow_calibrations_and_balance(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Rebuild from primitive station fields even when called on an older master
    # table, so an archived heterogeneous target cannot bypass the correction.
    out = compose_grdc_calibration_targets(df)
    calibration_specs = {
        "volga": ("volga_discharge_km3_month", "runoff_volga_km3_proxy"),
        "kura_aras": ("grdc_kura_aras_surra_km3_month", "runoff_kura_araks_km3_proxy"),
        "ural": ("grdc_ural_best_km3_month", "runoff_ural_with_region_km3_proxy"),
        "terek": ("grdc_terek_vladikavkaz_km3_month", "runoff_terek_km3_proxy"),
        "sulak": ("grdc_sulak_kazikumukhskoye_koysu_km3_month", "runoff_sulak_km3_proxy"),
        "sefirdroor": ("grdc_sefirdrud_component_sum_km3_month", "runoff_sefirdroor_km3_proxy"),
    }
    rows = []
    for basin, (obs_col, proxy_col) in calibration_specs.items():
        # Never reuse a stale calibrated column when a target becomes invalid.
        out[f"inflow_{basin}_km3_calibrated_proxy"] = np.nan
        if obs_col not in out.columns or proxy_col not in out.columns:
            rows.append(
                {
                    "basin": basin,
                    "observed_col": obs_col,
                    "proxy_col": proxy_col,
                    "status": "missing_columns",
                    "n": 0,
                    "slope": np.nan,
                    "intercept": np.nan,
                    "r2": np.nan,
                    "first_month": "",
                    "last_month": "",
                }
            )
            continue
        calibrated, meta = fit_proxy_calibration(out, basin, obs_col, proxy_col)
        out[f"inflow_{basin}_km3_calibrated_proxy"] = calibrated
        rows.append(meta)

    if "volga_discharge_m3s" in out.columns:
        out["volga_discharge_km3_month"] = m3s_to_km3_month(out["volga_discharge_m3s"])
    elif "grdc_volga_volgograd_km3_month" in out.columns:
        out["volga_discharge_km3_month"] = out["grdc_volga_volgograd_km3_month"]

    best_specs = {
        "volga": ("volga_discharge_km3_month", "inflow_volga_km3_calibrated_proxy", "runoff_volga_km3_proxy"),
        "kura_aras": ("grdc_kura_aras_surra_km3_month", "inflow_kura_aras_km3_calibrated_proxy", "runoff_kura_araks_km3_proxy"),
        "ural": (None, "inflow_ural_km3_calibrated_proxy", "runoff_ural_with_region_km3_proxy"),
        "terek": (None, "inflow_terek_km3_calibrated_proxy", "runoff_terek_km3_proxy"),
        "sulak": (None, "inflow_sulak_km3_calibrated_proxy", "runoff_sulak_km3_proxy"),
        "sefirdroor": (None, "inflow_sefirdroor_km3_calibrated_proxy", "runoff_sefirdroor_km3_proxy"),
        "atrek": (None, None, "runoff_atrek_km3_proxy"),
        "emba": (None, None, "runoff_emba_km3_proxy"),
    }

    best_cols = []
    for basin, (direct_col, calibrated_col, proxy_col) in best_specs.items():
        pieces = []
        source = pd.Series("", index=out.index, dtype=object)
        if direct_col and direct_col in out.columns:
            pieces.append(out[direct_col])
            source = source.mask(out[direct_col].notna(), "observed")
        if calibrated_col and calibrated_col in out.columns:
            pieces.append(out[calibrated_col])
            source = source.mask(source.eq("") & out[calibrated_col].notna(), "calibrated_proxy")
        # Raw runoff is an explicit approximation for Atrek/Emba only. A failed
        # discharge calibration must not silently turn into raw basin runoff.
        if basin in ("atrek", "emba") and proxy_col and proxy_col in out.columns:
            pieces.append(out[proxy_col])
            source = source.mask(source.eq("") & out[proxy_col].notna(), "raw_proxy")
        if pieces:
            best = pieces[0].copy()
            for piece in pieces[1:]:
                best = best.combine_first(piece)
            out[f"inflow_{basin}_km3_best"] = best
            out[f"inflow_{basin}_source"] = source.where(source.ne(""), np.nan)
            best_cols.append(f"inflow_{basin}_km3_best")
        else:
            out[f"inflow_{basin}_km3_best"] = np.nan
            out[f"inflow_{basin}_source"] = np.nan

    if best_cols:
        required = [f"inflow_{basin}_km3_best" for basin in best_specs]
        out["estimated_river_inflow_km3"] = complete_component_sum(out, required)
        nonvolga_cols = [c for c in required if c != "inflow_volga_km3_best"]
        out["estimated_nonvolga_inflow_km3"] = complete_component_sum(out, nonvolga_cols)
    if {"pe_sea_km3", "estimated_river_inflow_km3"} <= set(out.columns):
        out["estimated_balance_km3"] = out["pe_sea_km3"] + out["estimated_river_inflow_km3"]
        # Do not manufacture a monthly confidence band from fixed percentages.
        # Component-specific, explicitly assumption-based period envelopes and
        # sampling intervals are computed in methodology_enhancements.py.
    if {"caspian_storage_change_km3", "estimated_balance_km3"} <= set(out.columns):
        out["water_balance_residual_km3"] = out["caspian_storage_change_km3"] - out["estimated_balance_km3"]
    return out, pd.DataFrame(rows)


def add_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    groups = {
        "altimetry": ["caspian_level_cm"],
        "gebco_volume": ["caspian_volume_km3"],
        "era5_caspian": ["p_sea_cm", "e_sea_cm"],
        "era5_land_basins": [c for c in out.columns if c.startswith("runoff_") and c.endswith("_km3_proxy")],
        "grdc_observed": [c for c in out.columns if c.startswith("grdc_") and c.endswith("_km3_month")],
        "aquastat": [c for c in out.columns if c.startswith("aquastat_")],
        "reservoirs": [c for c in out.columns if c.startswith("reservoir_caspian_basin_")],
        "tws": [c for c in out.columns if "_tws" in c or c.startswith("wg_") or c.startswith("glws_")],
    }
    for name, cols in groups.items():
        cols = [c for c in cols if c in out.columns]
        if cols:
            out[f"missing_{name}_flag"] = (~out[cols].notna().any(axis=1)).astype(int)
    return out


def load_legacy_research_context(manifest_rows: list[dict]) -> pd.DataFrame:
    path = PATHS["legacy_ml"]
    if not path.exists():
        manifest_rows.append(source_manifest_row("legacy_research_context", "missing", path, None, "legacy ML dataset missing"))
        return pd.DataFrame(index=month_index())
    legacy = read_monthly_csv(path)

    def keep_col(col: str) -> bool:
        if any(tag in col for tag in ("_lag", "_roll", "_diff")):
            return False
        if col in {"month", "sin_month", "cos_month", "year_frac"}:
            return False
        if col in {"caspian_raw_cm", "caspian_deseasoned_cm", "volga_raw_cm", "volga_deseasoned_cm"}:
            return True
        if col.startswith("wg_") or col.startswith("glws_"):
            return True
        if "_tws_" in col or col.endswith("_tws_cm") or col.endswith("_tws_raw_cm"):
            return True
        return False

    kept = legacy[[c for c in legacy.columns if keep_col(c)]].copy()
    manifest_rows.append(
        source_manifest_row(
            "legacy_research_context",
            "loaded",
            path.relative_to(OUT_DIR.parent),
            kept,
            "GRACE/GLWS/WaterGAP context columns from existing final dataset, excluding lag/roll features",
        )
    )
    return kept


def add_lags_and_rolls(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    additions: dict[str, pd.Series] = {}
    for col in columns:
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        for lag in LAG_MONTHS:
            name = f"{col}_lag{lag}"
            if name not in out.columns and name not in additions:
                additions[name] = out[col].shift(lag)
        for window in ROLL_WINDOWS:
            name = f"{col}_roll{window}_mean"
            if name not in out.columns and name not in additions:
                additions[name] = out[col].rolling(window).mean()
        name = f"{col}_diff1"
        if name not in out.columns and name not in additions:
            additions[name] = out[col].diff()
    if additions:
        out = pd.concat([out, pd.DataFrame(additions, index=out.index)], axis=1)
    return out


def drop_all_null_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if df.columns.has_duplicates:
        df = df.loc[:, ~df.columns.duplicated()].copy()
    # Keep unavailable required components visible to downstream tables and QC.
    null_cols = [c for c in df.columns if c not in REQUIRED_BUDGET_COLUMNS and df[c].isna().all()]
    return df.drop(columns=null_cols), null_cols


def build_period_attribution(attr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, start, end in ATTRIBUTION_PERIODS:
        period_start = pd.Timestamp(start)
        period_end = pd.Timestamp(end)
        boundary_start = period_start - pd.offsets.MonthBegin(1)
        sub = period_frame(attr, start, end)
        if "caspian_level_cm" in attr.columns and {boundary_start, period_end} <= set(attr.index):
            endpoints = pd.to_numeric(attr.loc[[boundary_start, period_end], "caspian_level_cm"], errors="coerce")
            level_change_cm = float(endpoints.iloc[1] - endpoints.iloc[0]) if endpoints.notna().all() else np.nan
        else:
            level_change_cm = np.nan
        years = len(sub) / 12.0
        def complete_sum(column: str) -> float:
            if column not in sub.columns:
                return np.nan
            return strict_sum(sub[column])

        rows.append(
            {
                "period": label,
                "start": start,
                "end": end,
                "level_change_start": str(boundary_start.date()),
                "months": len(sub),
                "level_change_cm": level_change_cm,
                "level_change_cm_per_year": level_change_cm / years if np.isfinite(level_change_cm) and years else np.nan,
                "storage_change_km3_sum": complete_sum("caspian_storage_change_km3"),
                "sea_pe_km3_sum": complete_sum("pe_sea_km3"),
                "river_inflow_km3_sum": complete_sum("estimated_river_inflow_km3"),
                "volga_inflow_km3_sum": complete_sum("inflow_volga_km3_best"),
                "nonvolga_inflow_km3_sum": complete_sum("estimated_nonvolga_inflow_km3"),
                "residual_km3_sum": complete_sum("water_balance_residual_km3"),
                "mean_total_withdrawal_km3_year": sub.get(
                    "aquastat_caspian_countries_total_water_withdrawal_km3_year",
                    pd.Series(index=sub.index),
                ).mean(),
                "mean_reservoir_capacity_km3": sub.get(
                    "reservoir_caspian_basin_capacity_km3_cumulative",
                    pd.Series(index=sub.index),
                ).mean(),
            }
        )
    return pd.DataFrame(rows)


def build_qc_report(master: pd.DataFrame, hypsometry_curve: pd.DataFrame) -> pd.DataFrame:
    validate_months(master.index)
    checks: list[dict] = []

    def add(name: str, passed: bool, value: str, notes: str) -> None:
        checks.append({"check": name, "status": "pass" if passed else "fail", "value": value, "notes": notes})

    area = master.get("caspian_area_km2", pd.Series(dtype=float)).dropna()
    add("gebco_area_positive", bool((area > 0).all() and not area.empty), f"{area.min():.1f}..{area.max():.1f}", "GEBCO sea area")
    add(
        "gebco_area_plausible",
        bool(not area.empty and area.median() > 250000 and area.median() < 450000),
        f"median={area.median():.1f}" if not area.empty else "missing",
        "Caspian area expected to be hundreds of thousands km2",
    )
    if not hypsometry_curve.empty:
        mono = hypsometry_curve["volume_km3"].is_monotonic_increasing
        add("gebco_volume_monotonic", bool(mono), str(mono), "volume must increase with water level")
    else:
        add("gebco_volume_monotonic", False, "missing", "hypsometry curve missing")

    if {"caspian_volume_km3", "caspian_storage_change_km3"} <= set(master.columns):
        err = (master["caspian_volume_km3"].diff() - master["caspian_storage_change_km3"]).abs().max()
        # Read-back CSVs round each of V[t], V[t-1] and dS to 6 decimals:
        # the worst-case combined rounding bound is 3 * 0.5e-6 km3.
        add("storage_change_matches_volume_diff", bool(pd.notna(err) and err <= 1.51e-6), f"max_abs_err={err}",
            "diff consistency; 1.5e-6 km3 CSV rounding bound plus floating-point allowance")

        period_errors = []
        for _, start, end in ATTRIBUTION_PERIODS:
            period_start = pd.Timestamp(start)
            period_end = pd.Timestamp(end)
            boundary_start = period_start - pd.offsets.MonthBegin(1)
            sub = master.loc[period_start:period_end, "caspian_storage_change_km3"]
            if (len(sub) != 12 * (period_end.year - period_start.year + 1) or sub.isna().any()
                    or not {boundary_start, period_end} <= set(master.index)):
                period_errors.append(np.nan)
                continue
            endpoint = master.loc[period_end, "caspian_volume_km3"] - master.loc[boundary_start, "caspian_volume_km3"]
            period_errors.append(float(sub.sum() - endpoint))
        max_period_error = max((abs(x) for x in period_errors if np.isfinite(x)), default=np.nan)
        add(
            "period_storage_matches_dec_to_dec_endpoints",
            bool(len(period_errors) == len(ATTRIBUTION_PERIODS) and all(np.isfinite(period_errors)) and max_period_error < 1e-5),
            f"max_abs_err={max_period_error}",
            "January-December dS sums must equal previous-December to current-December volume change",
        )

    e = master.get("e_sea_cm", pd.Series(dtype=float)).dropna()
    add("era5_evaporation_sign_preserved", bool(not e.empty and e.mean() < 0), f"mean={e.mean():.3f}", "ERA5 e is negative loss")

    grdc_cols = [c for c in master.columns if c.startswith("grdc_") and (c.endswith("_m3s") or c.endswith("_km3_month"))]
    if grdc_cols:
        has_bad = bool((master[grdc_cols] == -999).any().any())
        add("grdc_missing_values_removed", not has_bad, str(has_bad), "-999 should be converted to NaN")

    aq_cols = [c for c in master.columns if c.startswith("aquastat_") and c.endswith("_km3_year")]
    if aq_cols:
        col = aq_cols[0]
        within_year_unique = master[[col]].assign(year=master.index.year).groupby("year")[col].nunique(dropna=True).max()
        add(
            "aquastat_repeated_not_interpolated",
            bool(within_year_unique <= 1),
            f"max_unique_per_year={within_year_unique}",
            "annual values repeated monthly",
        )

    inflows = period_frame(master, "1993-01-01", "2025-12-01").reindex(columns=INFLOW_COLUMNS)
    counts = np.isfinite(inflows).sum(axis=1)
    add(
        "inflow_basin_coverage_complete",
        bool(counts.eq(len(INFLOW_COLUMNS)).all()),
        f"min_basins={int(counts.min())}/{len(INFLOW_COLUMNS)}",
        "All eight named basin inflows required in all 396 attribution months; missing is not zero",
    )

    all_null = [c for c in master.columns if c not in REQUIRED_BUDGET_COLUMNS and master[c].isna().all()]
    add("no_all_null_columns", len(all_null) == 0, f"unexpected_count={len(all_null)}",
        "Required unavailable budget columns retained intentionally; coverage checked separately. " + "|".join(all_null[:20]))
    return pd.DataFrame(checks)


def main() -> None:
    ensure_output_dirs()
    manifest_rows: list[dict] = []
    master = pd.DataFrame(index=month_index())

    basin_areas = {spec.key: basin_area_km2(spec.path) for spec in BASINS if spec.path.exists()}
    basin_area_df = pd.DataFrame(
        [{"basin": key, "area_km2": value} for key, value in sorted(basin_areas.items())]
    )
    basin_area_df.to_csv(SOURCE_LAYER_DIR / "basin_area_registry.csv", index=False, float_format="%.6f")

    csv_sources = [
        ("altimetry", PATHS["altimetry"], None),
        ("era5_caspian", PATHS["era5_caspian"], None),
        ("era5_volga", PATHS["era5_volga"], None),
        ("era5_other_basins", PATHS["era5_other_basins"], None),
        ("climate_indices", PATHS["climate_indices"], None),
        ("volga_discharge", PATHS["volga_discharge"], None),
    ]
    for source_name, path, rename in csv_sources:
        layer = load_csv_source(path, source_name, manifest_rows, rename=rename)
        master = master.join(layer, how="left")

    if "volga_discharge_m3s" in master.columns:
        master["volga_discharge_km3_month"] = m3s_to_km3_month(master["volga_discharge_m3s"])

    gebco_monthly, hypsometry_curve, ref_area_km2 = compute_gebco_hypsometry(manifest_rows)
    master = master.join(gebco_monthly, how="left", rsuffix="_gebco")

    gldas = standardize_gldas(manifest_rows)
    master = master.join(gldas, how="left", rsuffix="_gldas")

    grdc = extract_grdc_targets(manifest_rows)
    master = master.join(grdc, how="left", rsuffix="_grdc")

    aquastat = build_aquastat_monthly(manifest_rows)
    master = master.join(aquastat, how="left")

    reservoirs = build_reservoir_features(manifest_rows)
    master = master.join(reservoirs, how="left")

    legacy = load_legacy_research_context(manifest_rows)
    legacy_new_cols = [c for c in legacy.columns if c not in master.columns]
    master = master.join(legacy[legacy_new_cols], how="left")

    master = derive_common_physical_features(master, ref_area_km2, basin_areas)
    master, calibration = add_inflow_calibrations_and_balance(master)
    master = add_missing_flags(master)
    master = master.sort_index()
    master.index.name = "date"
    master, dropped_master = drop_all_null_columns(master)

    attribution = master.loc[pd.Timestamp(ATTRIBUTION_START) : pd.Timestamp(ATTRIBUTION_END)].copy()
    attribution, dropped_attr = drop_all_null_columns(attribution)
    period_attr = build_period_attribution(attribution)

    legacy_ml = read_monthly_csv(PATHS["legacy_ml"]) if PATHS["legacy_ml"].exists() else pd.DataFrame(index=month_index())
    grace = master.loc[pd.Timestamp(GRACE_START) : pd.Timestamp(GRACE_END)].copy()
    if not legacy_ml.empty:
        legacy_ml = legacy_ml.loc[pd.Timestamp(GRACE_START) : pd.Timestamp(GRACE_END)].copy()
        add_cols = [c for c in grace.columns if c not in legacy_ml.columns]
        grace_ml = legacy_ml.join(grace[add_cols], how="outer")
    else:
        grace_ml = grace
    lag_cols = [
        c
        for c in (
            "caspian_storage_change_km3",
            "pe_sea_km3",
            "estimated_river_inflow_km3",
            "inflow_volga_km3_best",
            "estimated_nonvolga_inflow_km3",
            "water_balance_residual_km3",
            "t2m_sea_c",
            "wind_speed_sea_ms",
            "gldas_volga_runoff_mm_month",
            "gldas_volga_soil_moisture_total_mm",
            "aquastat_caspian_countries_total_water_withdrawal_km3_year",
        )
        if c in grace_ml.columns
    ]
    grace_ml = add_lags_and_rolls(grace_ml, lag_cols)
    grace_ml = grace_ml.sort_index()
    grace_ml.index.name = "date"
    grace_ml, dropped_grace = drop_all_null_columns(grace_ml)

    missingness = pd.DataFrame(
        [
            {
                "column": col,
                "non_null": int(master[col].notna().sum()),
                "missing": int(master[col].isna().sum()),
                "missing_fraction": float(master[col].isna().mean()),
                "dtype": str(master[col].dtype),
            }
            for col in master.columns
        ]
    ).sort_values(["missing_fraction", "column"], ascending=[False, True])

    qc = build_qc_report(master, hypsometry_curve)
    calibration.to_csv(RUNOFF_CALIBRATION_PATH, index=False, float_format="%.6f")
    period_attr.to_csv(PERIOD_ATTRIBUTION_PATH, index=False, float_format="%.6f")
    master.to_csv(MASTER_DATASET_PATH, float_format="%.6f")
    attribution.to_csv(ATTRIBUTION_DATASET_PATH, float_format="%.6f")
    grace_ml.to_csv(GRACE_ML_DATASET_PATH, float_format="%.6f")
    pd.DataFrame(manifest_rows).to_csv(PIPELINE_MANIFEST_PATH, index=False)
    missingness.to_csv(MISSINGNESS_REPORT_PATH, index=False, float_format="%.6f")
    qc.to_csv(PIPELINE_QC_PATH, index=False)

    log("=" * 72)
    log("CASPIAN OPTIMIZED PIPELINE DONE")
    log(f"Master:      {MASTER_DATASET_PATH} | {master.shape[0]} rows x {master.shape[1]} cols")
    log(f"Attribution: {ATTRIBUTION_DATASET_PATH} | {attribution.shape[0]} rows x {attribution.shape[1]} cols")
    log(f"GRACE ML:    {GRACE_ML_DATASET_PATH} | {grace_ml.shape[0]} rows x {grace_ml.shape[1]} cols")
    log(f"Manifest:    {PIPELINE_MANIFEST_PATH}")
    log(f"QC:          {PIPELINE_QC_PATH}")
    if dropped_master or dropped_attr or dropped_grace:
        log(
            "Dropped all-null columns: "
            f"master={len(dropped_master)}, attribution={len(dropped_attr)}, grace_ml={len(dropped_grace)}"
        )
    failed = qc.loc[qc["status"] != "pass"]
    if not failed.empty:
        warnings.warn("Some QC checks failed:\n" + failed.to_string(index=False))


if __name__ == "__main__":
    main()

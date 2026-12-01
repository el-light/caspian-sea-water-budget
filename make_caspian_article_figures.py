from __future__ import annotations

import math
import os
import warnings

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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.signal import coherence, welch
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score

from caspian_pipeline_config import (
    ARTICLE_FIGURE_DIR,
    ATTRIBUTION_DATASET_PATH,
    BALANCE_BASIN_KEYS,
    BASINS,
    DIAGNOSTIC_DIR,
    GRACE_ML_DATASET_PATH,
    MASTER_DATASET_PATH,
    MISSINGNESS_REPORT_PATH,
    PATHS,
    PERIOD_ATTRIBUTION_PATH,
    PIPELINE_MANIFEST_PATH,
    RUNOFF_CALIBRATION_PATH,
    SOURCE_LAYER_DIR,
    ensure_output_dirs,
)


ML_IMPORTANCE_NOTE_PATH = DIAGNOSTIC_DIR / "ml_permutation_importance_note.md"


try:
    import geopandas as gpd
except Exception as exc:  # pragma: no cover
    raise RuntimeError("Run in the `ds` conda environment so geopandas is available.") from exc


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


def read_monthly(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    return df.sort_index()


def savefig(fig: plt.Figure, directory, stem: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def text_panel(ax, title: str, text: str) -> None:
    ax.axis("off")
    ax.set_title(title, loc="left")
    ax.text(0.02, 0.98, text, ha="left", va="top", transform=ax.transAxes, family="monospace", fontsize=9)


def data_coverage_timeline(master: pd.DataFrame, manifest: pd.DataFrame) -> None:
    groups = {
        "Altimetry level": ["caspian_level_cm"],
        "GEBCO volume": ["caspian_volume_km3"],
        "ERA5 sea P/E": ["p_sea_cm", "e_sea_cm"],
        "ERA5-Land basins": ["estimated_river_inflow_km3"],
        "GRDC observed": [c for c in master.columns if c.startswith("grdc_") and c.endswith("_km3_month")],
        "GLDAS Volga": ["gldas_volga_runoff_mm_month"],
        "GRACE/WaterGAP/GLWS": [c for c in master.columns if "_tws" in c or c.startswith("wg_") or c.startswith("glws_")],
        "AQUASTAT": [c for c in master.columns if c.startswith("aquastat_")],
        "Reservoirs": [c for c in master.columns if c.startswith("reservoir_caspian_basin_")],
    }
    rows = []
    for label, cols in groups.items():
        cols = [c for c in cols if c in master.columns]
        if not cols:
            continue
        mask = master[cols].notna().any(axis=1)
        if mask.any():
            rows.append((label, master.index[mask][0], master.index[mask][-1], int(mask.sum())))

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (label, start, end, months) in enumerate(rows):
        ax.hlines(i, start, end, lw=8, color=plt.cm.tab20(i % 20))
        ax.text(end, i, f"  {months} mo", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_title("Data coverage by source")
    ax.set_xlabel("Year")
    ax.set_ylim(-0.8, len(rows) - 0.2)
    savefig(fig, ARTICLE_FIGURE_DIR, "fig01_data_coverage_timeline")

    fig, ax = plt.subplots(figsize=(12, 5))
    status_counts = manifest["status"].value_counts() if "status" in manifest.columns else pd.Series(dtype=int)
    ax.bar(status_counts.index.astype(str), status_counts.values, color="#4477AA")
    ax.set_title("Pipeline source manifest status")
    ax.set_ylabel("Sources")
    savefig(fig, DIAGNOSTIC_DIR, "diag01_manifest_status")


def map_basins_stations_reservoirs() -> None:
    fig, ax = plt.subplots(figsize=(10, 9))
    try:
        sea = gpd.read_file(PATHS["caspian_polygon"]).to_crs("EPSG:4326")
        sea.plot(ax=ax, color="#b9dff2", edgecolor="#22577a", linewidth=1.0, label="Caspian Sea")
    except Exception as exc:
        warnings.warn(f"Could not plot Caspian polygon: {exc}")

    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(BASINS))))
    for i, spec in enumerate(BASINS):
        if not spec.path.exists():
            continue
        try:
            gdf = gpd.read_file(spec.path).to_crs("EPSG:4326")
            gdf.boundary.plot(ax=ax, color=colors[i], linewidth=0.9, label=spec.label)
        except Exception as exc:
            warnings.warn(f"Could not plot basin {spec.key}: {exc}")

    if PATHS["gdw_barriers"].exists():
        try:
            dams = gpd.read_file(PATHS["gdw_barriers"], bbox=(29, 32, 64, 65)).to_crs("EPSG:4326")
            if len(dams) > 1500:
                dams = dams.sample(1500, random_state=42)
            dams.plot(ax=ax, markersize=5, color="#6c757d", alpha=0.35, label="GDW dams")
        except Exception as exc:
            warnings.warn(f"Could not plot GDW dams: {exc}")

    inv_path = PATHS["grdc_inventory"]
    if inv_path.exists():
        inv = pd.read_csv(inv_path)
        keep = inv[inv["target_group"].isin(["Volga", "Kura/Aras", "Ural", "Terek", "Sulak", "Sefidrud"])]
        ax.scatter(keep["lon"], keep["lat"], s=42, c="#D55E00", edgecolor="white", linewidth=0.5, label="GRDC target stations")
        # Fixed, station-specific offsets keep nearby labels legible and make
        # repeat builds deterministic. The two Sefidrud tributary gauges are
        # deliberately placed on opposite sides of their tightly clustered
        # markers; leader lines preserve the station-to-label association.
        station_label_specs = {
            "ORENBURG": ("Ural (Orenburg)", (7, 8), "left", "bottom"),
            "KUSHUM": ("Ural (Kushum)", (-7, -8), "right", "top"),
            "VOLGOGRAD POWER PLANT": ("Volga", (7, 7), "left", "bottom"),
            "VLADIKAVKAZ (ORDZHONIKIDZE)": ("Terek", (7, 5), "left", "bottom"),
            "GUERGUEBIL": ("Sulak (Guerguebil)", (7, 5), "left", "bottom"),
            "SURRA": ("Kura (Surra)", (7, 5), "left", "bottom"),
            "GILVAN": ("Qezel Owzan (Gilvan)", (-12, 17), "right", "bottom"),
            "LOOSHAN": ("Shahrud (Looshan)", (12, -17), "left", "top"),
        }
        for _, row in keep.iterrows():
            station_name = str(row["station_name"]).strip().upper()
            fallback_label = str(row["river_name"]).title()
            label, offset, horizontal, vertical = station_label_specs.get(
                station_name,
                (fallback_label, (7, 5), "left", "bottom"),
            )
            ax.annotate(
                label,
                xy=(row["lon"], row["lat"]),
                xytext=offset,
                textcoords="offset points",
                ha=horizontal,
                va=vertical,
                fontsize=7,
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
                arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.55, "shrinkA": 1, "shrinkB": 3},
                zorder=5,
            )

    ax.set_xlim(29, 64)
    ax.set_ylim(32, 65)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Caspian Sea, drainage basins, GRDC stations, and reservoirs")
    legend_handles = [
        Patch(facecolor="#b9dff2", edgecolor="#22577a", label="Caspian Sea"),
        Line2D([0], [0], color="#0072B2", lw=1.2, label="Basin boundaries"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#6c757d", markersize=5, alpha=0.6, label="GDW dams"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#D55E00", markeredgecolor="white", markersize=7, label="GRDC target stations"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=True, fontsize=8)
    savefig(fig, ARTICLE_FIGURE_DIR, "fig02_map_basins_stations_reservoirs")


def level_and_volume(attr: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(attr.index, attr["caspian_level_cm"] / 100.0, color="#0072B2")
    axes[0].set_ylabel("Level [m]")
    axes[0].set_title("Caspian Sea level and GEBCO-derived volume")

    axes[1].plot(attr.index, attr["caspian_volume_km3"], color="#009E73")
    axes[1].set_ylabel("Volume [km3]")

    axes[2].bar(attr.index, attr["caspian_storage_change_km3"], width=25, color="#CC79A7", alpha=0.8)
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_ylabel("Monthly change [km3]")
    axes[2].set_xlabel("Year")
    savefig(fig, ARTICLE_FIGURE_DIR, "fig03_level_volume_storage_change")


def hypsometry_curve(attr: pd.DataFrame) -> None:
    curve_path = SOURCE_LAYER_DIR / "gebco_caspian_hypsometry_curve.csv"
    curve = pd.read_csv(curve_path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(curve["level_m"], curve["area_km2"] / 1000.0, color="#0072B2")
    axes[0].scatter(attr["caspian_level_m"], attr["caspian_area_km2"] / 1000.0, s=8, color="#D55E00", alpha=0.4)
    axes[0].set_xlabel("Water level [m]")
    axes[0].set_ylabel("Area [1000 km2]")
    axes[0].set_title("Hypsometry: area")

    axes[1].plot(curve["level_m"], curve["volume_km3"], color="#009E73")
    axes[1].scatter(attr["caspian_level_m"], attr["caspian_volume_km3"], s=8, color="#D55E00", alpha=0.4)
    axes[1].set_xlabel("Water level [m]")
    axes[1].set_ylabel("Volume [km3]")
    axes[1].set_title("Hypsometry: volume")
    savefig(fig, ARTICLE_FIGURE_DIR, "fig04_gebco_hypsometry")


def water_balance_decomposition(attr: pd.DataFrame) -> None:
    annual_cols = [
        "caspian_storage_change_km3",
        "pe_sea_km3",
        "estimated_river_inflow_km3",
        "water_balance_residual_km3",
    ]
    annual_source = attr[annual_cols]
    annual_counts = annual_source.resample("YS").count().min(axis=1)
    annual = annual_source.resample("YS").sum(min_count=12).loc[annual_counts >= 12]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=False)
    axes[0].plot(attr.index, attr["caspian_storage_change_km3"], label="Observed storage change", color="black", lw=1)
    axes[0].plot(attr.index, attr["pe_sea_km3"], label="Sea P-E", color="#56B4E9", alpha=0.8)
    axes[0].plot(attr.index, attr["estimated_river_inflow_km3"], label="Estimated river inflow", color="#009E73", alpha=0.8)
    axes[0].plot(attr.index, attr["water_balance_residual_km3"], label="Residual / unclosed balance", color="#D55E00", alpha=0.8)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_ylabel("Monthly km3")
    axes[0].set_title("Monthly water-balance components")
    axes[0].legend(ncol=2)

    x = np.arange(len(annual))
    width = 0.22
    axes[1].bar(x - width, annual["caspian_storage_change_km3"], width, label="Observed dV", color="black")
    axes[1].bar(x, annual["pe_sea_km3"], width, label="Sea P-E", color="#56B4E9")
    axes[1].bar(x + width, annual["estimated_river_inflow_km3"], width, label="River inflow", color="#009E73")
    axes[1].plot(x, annual["water_balance_residual_km3"], "o-", label="Residual / unclosed balance", color="#D55E00")
    axes[1].set_xticks(x[:: max(1, len(x) // 12)])
    axes[1].set_xticklabels([str(d.year) for d in annual.index][:: max(1, len(x) // 12)], rotation=45)
    axes[1].set_ylabel("Annual km3")
    axes[1].legend(ncol=4)
    savefig(fig, ARTICLE_FIGURE_DIR, "fig05_water_balance_decomposition")


def attribution_bars() -> None:
    period = pd.read_csv(PERIOD_ATTRIBUTION_PATH)
    period["years"] = period["months"] / 12.0
    cols = [
        "storage_change_km3_sum",
        "sea_pe_km3_sum",
        "river_inflow_km3_sum",
        "residual_km3_sum",
    ]
    labels = ["Observed dV", "Sea P-E", "River inflow", "Residual / unclosed balance"]
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(period))
    width = 0.18
    for i, (col, label) in enumerate(zip(cols, labels)):
        ax.bar(x + (i - 1.5) * width, period[col] / period["years"], width, label=label)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(period["period"])
    ax.set_ylabel("Annualized water-balance component [km3/year]")
    ax.set_title("Annualized water-balance components by analysis period")
    ax.legend(ncol=4)
    savefig(fig, ARTICLE_FIGURE_DIR, "fig06_period_attribution_bars")


def volga_nonvolga(attr: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(attr.index, attr["inflow_volga_km3_best"], label="Volga", color="#0072B2")
    axes[0].plot(attr.index, attr["estimated_nonvolga_inflow_km3"], label="Non-Volga total", color="#E69F00")
    axes[0].set_ylabel("Monthly km3")
    axes[0].set_title("Volga vs non-Volga inflow contribution")
    axes[0].legend()

    total = pd.to_numeric(attr["estimated_river_inflow_km3"], errors="coerce")
    ratio = pd.to_numeric(attr["inflow_volga_km3_best"], errors="coerce").divide(total.where(total > 0))
    ratio = ratio.where(np.isfinite(ratio) & ratio.between(0, 1))
    axes[1].plot(attr.index, ratio, color="#009E73")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Volga share")
    axes[1].set_xlabel("Year")
    savefig(fig, ARTICLE_FIGURE_DIR, "fig07_volga_nonvolga_inflow")


def observed_proxy_validation(master: pd.DataFrame) -> None:
    calib = pd.read_csv(RUNOFF_CALIBRATION_PATH)
    fitted = calib[calib["status"].eq("fitted")].head(6)
    n = max(1, len(fitted))
    cols = 2
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4.8 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, row) in zip(axes.ravel(), fitted.iterrows()):
        ax.axis("on")
        obs = row["observed_col"]
        proxy = row["proxy_col"]
        pair = master[[obs, proxy]].dropna()
        ax.scatter(pair[proxy], pair[obs], s=16, alpha=0.55, color="#0072B2")
        if len(pair) > 1:
            xx = np.linspace(pair[proxy].min(), pair[proxy].max(), 50)
            yy = row["intercept"] + row["slope"] * xx
            ax.plot(xx, yy, color="#D55E00", lw=1.5)
        ax.set_title(f"{row['basin']} proxy validation, R2={row['r2']:.2f}")
        ax.set_xlabel("ERA5-Land runoff proxy [km3/mo]")
        ax.set_ylabel("Observed GRDC [km3/mo]")
    fig.subplots_adjust(hspace=0.55, wspace=0.28)
    savefig(fig, ARTICLE_FIGURE_DIR, "fig08_grdc_observed_vs_runoff_proxy")


def tws_comparison(master: pd.DataFrame) -> None:
    cols = [
        c
        for c in (
            "caspian_deseasoned_cm",
            "volga_deseasoned_cm",
            "wg_volga_deseasoned_cm",
            "glws_volga_deseasoned_cm",
            "kura_tws_cm",
            "ural_tws_cm",
            "wg_kura_araks_deseasoned_cm",
            "wg_ural_with_region_deseasoned_cm",
        )
        if c in master.columns
    ]
    fig, ax = plt.subplots(figsize=(13, 6))
    for col in cols:
        s = master[col].dropna()
        if len(s) == 0:
            continue
        ax.plot(s.index, s - s.mean(), label=col, lw=1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Centered anomaly [cm]")
    ax.set_title("GRACE/GLWS/WaterGAP storage comparison")
    ax.legend(ncol=2, fontsize=7)
    savefig(fig, ARTICLE_FIGURE_DIR, "fig09_tws_cross_source_comparison")


def human_pressure(attr: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    withdraw = "aquastat_caspian_countries_total_water_withdrawal_km3_year"
    irrig = "aquastat_caspian_countries_irrigation_area_1000ha"
    cap = "reservoir_caspian_basin_capacity_km3_cumulative"
    if withdraw in attr.columns:
        axes[0].plot(attr.index, attr[withdraw], color="#D55E00")
    axes[0].set_ylabel("Withdrawals [km3/yr]")
    axes[0].set_title("Human water-use and regulation context")
    if irrig in attr.columns:
        axes[1].plot(attr.index, attr[irrig], color="#009E73")
    axes[1].set_ylabel("Irrigation [1000 ha]")
    if cap in attr.columns:
        axes[2].plot(attr.index, attr[cap], color="#0072B2", label="Cumulative reservoir capacity")
    if "water_balance_residual_km3" in attr.columns:
        axes[2].plot(
            attr.index,
            attr["water_balance_residual_km3"].rolling(12).mean(),
            color="#CC79A7",
            label="Residual / unclosed balance 12-mo mean",
        )
    axes[2].set_ylabel("km3")
    axes[2].legend()
    savefig(fig, ARTICLE_FIGURE_DIR, "fig10_human_pressure_context")


def spectral_coherence(attr: pd.DataFrame) -> None:
    target = attr["caspian_storage_change_km3"].dropna()
    driver = attr["pe_sea_km3"].reindex(target.index)
    if "estimated_river_inflow_km3" in attr.columns:
        driver = driver.add(attr["estimated_river_inflow_km3"].reindex(target.index), fill_value=np.nan)
    pair = pd.concat([target, driver], axis=1).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    if len(pair) > 48:
        x = pair.iloc[:, 0].to_numpy()
        y = pair.iloc[:, 1].to_numpy()
        fs = 12.0
        f1, p1 = welch(x - np.mean(x), fs=fs, nperseg=min(96, len(x)))
        f2, p2 = welch(y - np.mean(y), fs=fs, nperseg=min(96, len(y)))
        axes[0].plot(1 / f1[1:], p1[1:], label="Observed dV")
        axes[0].plot(1 / f2[1:], p2[1:], label="Estimated balance")
        axes[0].set_xscale("log")
        axes[0].invert_xaxis()
        axes[0].set_xlabel("Period [months]")
        axes[0].set_ylabel("PSD")
        axes[0].set_title("Spectral power")
        axes[0].legend()

        fc, coh = coherence(x - np.mean(x), y - np.mean(y), fs=fs, nperseg=min(96, len(x)))
        axes[1].plot(1 / fc[1:], coh[1:], color="#D55E00")
        axes[1].set_xscale("log")
        axes[1].invert_xaxis()
        axes[1].set_ylim(0, 1)
        axes[1].set_xlabel("Period [months]")
        axes[1].set_ylabel("Coherence")
        axes[1].set_title("Welch spectral power and coherence diagnostic")
    else:
        text_panel(axes[0], "Spectral diagnostics", "Not enough complete monthly data")
        axes[1].axis("off")
    savefig(fig, ARTICLE_FIGURE_DIR, "fig11_spectral_coherence_diagnostics")


def ml_importance(grace_ml: pd.DataFrame) -> None:
    target = "caspian_storage_change_km3"
    candidate_patterns = (
        "pe_sea_km3",
        "estimated_river_inflow_km3",
        "inflow_volga_km3_best",
        "estimated_nonvolga_inflow_km3",
        "t2m_sea_c",
        "wind_speed_sea_ms",
        "gldas_volga_runoff_mm_month",
        "aquastat_caspian_countries_total_water_withdrawal",
        "wg_volga",
        "glws_volga",
        "volga_deseasoned",
    )
    feature_cols = [
        c
        for c in grace_ml.columns
        if c != target
        and pd.api.types.is_numeric_dtype(grace_ml[c])
        and any(pat in c for pat in candidate_patterns)
        and ("_lead" not in c)
    ][:80]
    model_df = grace_ml[[target] + feature_cols].dropna()
    fig, ax = plt.subplots(figsize=(10, 7))
    note = [
        "# Exploratory time-split permutation importance",
        "",
        "This diagnostic is exploratory and should not be interpreted as causal attribution.",
        "The figure uses a chronological train/test split and permutation importance on the held-out period.",
        "",
    ]
    if len(model_df) < 60 or len(feature_cols) < 3:
        text_panel(ax, "Exploratory time-split permutation importance", f"Insufficient complete rows: {len(model_df)}")
        note.append(f"Status: insufficient complete rows (`{len(model_df)}`) or feature count (`{len(feature_cols)}`).")
    else:
        split = int(len(model_df) * 0.7)
        train = model_df.iloc[:split]
        test = model_df.iloc[split:]
        x_train = train[feature_cols]
        y_train = train[target]
        x_test = test[feature_cols]
        y_test = test[target]
        model = RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=4, random_state=42, n_jobs=1)
        model.fit(x_train, y_train)
        score = r2_score(y_test, model.predict(x_test))
        perm = permutation_importance(model, x_test, y_test, n_repeats=20, random_state=42, n_jobs=1)
        imp = pd.DataFrame({"feature": feature_cols, "importance": perm.importances_mean}).sort_values(
            "importance", ascending=False
        ).head(15)
        ax.barh(imp["feature"][::-1], imp["importance"][::-1], color="#4477AA")
        ax.set_title(f"Exploratory time-split permutation importance, test R2={score:.2f}")
        ax.set_xlabel("Permutation importance")
        imp.to_csv(DIAGNOSTIC_DIR / "ml_permutation_importance.csv", index=False, float_format="%.6f")
        note.append(f"Status: fitted. Held-out test R2: `{score:.3f}`.")
        note.append(f"Feature count before top-15 filtering: `{len(feature_cols)}`.")
    ML_IMPORTANCE_NOTE_PATH.write_text("\n".join(note) + "\n")
    savefig(fig, ARTICLE_FIGURE_DIR, "fig12_ml_permutation_importance")


def diagnostics(master: pd.DataFrame, attr: pd.DataFrame) -> None:
    miss = pd.read_csv(MISSINGNESS_REPORT_PATH).head(60)
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.barh(miss["column"][::-1], miss["missing_fraction"][::-1], color="#999999")
    ax.set_xlabel("Missing fraction")
    ax.set_title("Highest-missing columns in master dataset")
    savefig(fig, DIAGNOSTIC_DIR, "diag02_missingness_bar")

    important = [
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
            "aquastat_caspian_countries_total_water_withdrawal_km3_year",
            "reservoir_caspian_basin_capacity_km3_cumulative",
        )
        if c in attr.columns
    ]
    corr = attr[important].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=75, ha="right", fontsize=7)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index, fontsize=7)
    ax.set_title("Correlation matrix of attribution variables")
    savefig(fig, DIAGNOSTIC_DIR, "diag03_correlation_matrix")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    season_cols = [c for c in ("p_sea_cm", "e_sea_cm", "estimated_river_inflow_km3", "caspian_storage_change_km3") if c in attr.columns]
    for ax, col in zip(axes.ravel(), season_cols):
        attr.groupby(attr.index.month)[col].mean().plot(ax=ax, marker="o")
        ax.set_title(col)
        ax.set_xlabel("Month")
    savefig(fig, DIAGNOSTIC_DIR, "diag04_seasonality_panels")

    # The upper panel uses calendar dates while the lower panel uses four
    # categorical epoch positions. Sharing x-axes collapses the epoch labels.
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
    axes[0].plot(attr.index, attr["water_balance_residual_km3"], color="#D55E00")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_title("Water-balance residual / unclosed balance")
    axes[0].set_ylabel("km3/month")
    uncertainty_path = ROOT / "output" / "methodology" / "component_uncertainty_propagation.csv"
    if uncertainty_path.exists():
        unc = pd.read_csv(uncertainty_path)
        x = np.arange(len(unc))
        axes[1].errorbar(
            x,
            unc["residual_km3_year"],
            yerr=unc["sigma_residual_km3_year"],
            fmt="o",
            capsize=5,
            color="#0072B2",
            ecolor="#56B4E9",
            linewidth=1.5,
            label="Residual with assumed order-of-magnitude envelope",
        )
        axes[1].axhline(0, color="black", lw=0.8)
        axes[1].set_xticks(x, unc["period"])
        axes[1].set_ylabel("km3/year")
        axes[1].set_title("Epoch residual and the assumed envelope used in Table 9")
        axes[1].legend()
    savefig(fig, DIAGNOSTIC_DIR, "diag05_residual_uncertainty")

    inv = pd.read_csv(PATHS["grdc_inventory"]) if PATHS["grdc_inventory"].exists() else pd.DataFrame()
    if not inv.empty:
        keep = inv[inv["target_group"].isin(["Volga", "Kura/Aras", "Ural", "Terek", "Sulak", "Sefidrud"])]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(keep["river_name"] + " / " + keep["station_name"], keep["valid_months"], color="#009E73")
        ax.set_xlabel("Valid months")
        ax.set_title("GRDC target station coverage")
        savefig(fig, DIAGNOSTIC_DIR, "diag06_grdc_station_coverage")

    basin_cols = []
    for key in BALANCE_BASIN_KEYS:
        for stem in (f"runoff_{key}_km3_proxy", f"snow_depth_{key}_m", f"soil_moisture_{key}_total"):
            if stem in master.columns:
                basin_cols.append(stem)
    basin_cols = basin_cols[:18]
    rows = int(math.ceil(len(basin_cols) / 3)) if basin_cols else 1
    fig, axes = plt.subplots(rows, 3, figsize=(15, max(4, rows * 3)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, col in zip(axes.ravel(), basin_cols):
        ax.axis("on")
        master[col].plot(ax=ax, lw=0.8)
        ax.set_title(col, fontsize=9)
    savefig(fig, DIAGNOSTIC_DIR, "diag07_basin_runoff_snow_soil_panels")


def main() -> None:
    ensure_output_dirs()
    ARTICLE_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)

    master = read_monthly(MASTER_DATASET_PATH)
    attr = read_monthly(ATTRIBUTION_DATASET_PATH)
    grace_ml = read_monthly(GRACE_ML_DATASET_PATH)
    manifest = pd.read_csv(PIPELINE_MANIFEST_PATH)

    log("[figures] article pack")
    data_coverage_timeline(master, manifest)
    map_basins_stations_reservoirs()
    level_and_volume(attr)
    hypsometry_curve(attr)
    water_balance_decomposition(attr)
    attribution_bars()
    volga_nonvolga(attr)
    observed_proxy_validation(master)
    tws_comparison(master)
    human_pressure(attr)
    spectral_coherence(attr)
    ml_importance(grace_ml)

    log("[figures] diagnostics")
    diagnostics(master, attr)
    log(f"Saved article figures to {ARTICLE_FIGURE_DIR}")
    log(f"Saved diagnostics to {DIAGNOSTIC_DIR}")


if __name__ == "__main__":
    main()

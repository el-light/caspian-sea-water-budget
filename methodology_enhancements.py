"""Methodology-enhancement analyses for the Caspian water-balance study.

This script adds the quantitative diagnostics requested in external methodological
review (reviewer comments 1-10): altimetry monthly-aggregation uncertainty,
change-point validation of the analysis epochs, runoff-proxy calibration metrics
beyond R^2 (RMSE, MAE, bias, NSE, KGE) with temporal hold-out validation,
component and propagated residual uncertainty (root-sum-square), level-trend
confidence intervals (OLS-HAC, Theil-Sen, Mann-Kendall), and GEBCO hypsometry
validation against published Caspian area/volume.

Post-submission additions: a third-product altimetry comparison against the
Hydroweb chain (C3S Lake Water Level v5.0), a cross-series change-point analysis
(sea level in three forms plus Volga inflow, non-Volga inflow, and over-sea P-E),
and a GRACE JPL-mascon cross-check of the altimetry+hypsometry storage term.

It is read-only with respect to the core pipeline: it consumes the already-built
output tables and the raw DAHITI file, and writes new tables/markdown into
output/methodology/. Run inside the project ``ds`` conda env:

    conda run --no-capture-output -n ds python methodology_enhancements.py
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from caspian_review_checks import calendar_block_starts, calendar_lag

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
MDIR = OUT / "methodology"
MDIR.mkdir(parents=True, exist_ok=True)

ATTR_PATH = OUT / "caspian_attribution_dataset.csv"
MASTER_PATH = OUT / "caspian_master_monthly_dataset.csv"
DAHITI_PATH = ROOT / "data" / "dahiti" / "dahiti.csv"
CURVE_PATH = OUT / "source_layers" / "gebco_caspian_hypsometry_curve.csv"
HYPS_MONTHLY_PATH = OUT / "source_layers" / "gebco_caspian_hypsometry_monthly.csv"
GPKG_PATH = ROOT / "data" / "CaspianSea.gpkg"
GREALM_PATH = ROOT / "data" / "altimetry_grealm" / "grealm_caspian_lake000270.10d.2.txt"
HYDROWEB_DIR = ROOT / "data" / "hydroweb"
GRACE_PATH = ROOT / "data" / "GRCTellus.JPL.200204_202505.GLO.RL06.3M.MSCNv04CRI.nc"

PERIODS = (
    ("1993-2002", 1993, 2002),
    ("2003-2010", 2003, 2010),
    ("2011-2017", 2011, 2017),
    ("2018-2025", 2018, 2025),
)

# Calibration obs/proxy pairs (same as build_caspian_optimized_pipeline.py).
CALIB_PAIRS = {
    "volga": ("volga_discharge_km3_month", "runoff_volga_km3_proxy"),
    "kura_aras": ("grdc_kura_aras_surra_km3_month", "runoff_kura_araks_km3_proxy"),
    "ural": ("grdc_ural_best_km3_month", "runoff_ural_with_region_km3_proxy"),
    "terek": ("grdc_terek_vladikavkaz_km3_month", "runoff_terek_km3_proxy"),
    "sulak": ("grdc_sulak_kazikumukhskoye_koysu_km3_month", "runoff_sulak_km3_proxy"),
    "sefirdroor": ("grdc_sefirdrud_component_sum_km3_month", "runoff_sefirdroor_km3_proxy"),
}

# best-estimate inflow column -> calibration basin key (for sigma_R weighting).
INFLOW_BEST_TO_CALIB = {
    "inflow_volga_km3_best": "volga",
    "inflow_kura_aras_km3_best": "kura_aras",
    "inflow_ural_km3_best": "ural",
    "inflow_terek_km3_best": "terek",
    "inflow_sulak_km3_best": "sulak",
    "inflow_sefirdroor_km3_best": "sefirdroor",
    "inflow_atrek_km3_best": "atrek",
    "inflow_emba_km3_best": "emba",
}

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def metrics(obs: np.ndarray, pred: np.ndarray) -> dict:
    obs = np.asarray(obs, float)
    pred = np.asarray(pred, float)
    err = pred - obs
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum((obs - pred) ** 2))
    ss_tot = float(np.sum((obs - obs.mean()) ** 2))
    nse = float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot
    r = float(np.corrcoef(obs, pred)[0, 1]) if obs.std() > 0 and pred.std() > 0 else float("nan")
    alpha = float(pred.std() / obs.std()) if obs.std() > 0 else float("nan")
    beta = float(pred.mean() / obs.mean()) if obs.mean() != 0 else float("nan")
    kge = float("nan")
    if all(np.isfinite([r, alpha, beta])):
        kge = 1.0 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    r2 = r ** 2 if np.isfinite(r) else float("nan")
    return dict(rmse=rmse, mae=mae, bias=bias, nse=nse, kge=kge, r=r, r2=r2,
                pbias_pct=100.0 * bias / obs.mean() if obs.mean() != 0 else float("nan"))


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    return df.round(4)


# ----------------------------------------------------------------------------
# 1. Altimetry (DAHITI) monthly-aggregation + uncertainty
# ----------------------------------------------------------------------------

def altimetry_uncertainty() -> pd.DataFrame:
    # Robust read: coercing datetime + dropping NaT removes any stray/non-data
    # trailing line without risking dropping a genuine last record.
    raw = pd.read_csv(DAHITI_PATH)
    raw["datetime"] = pd.to_datetime(raw["datetime"], errors="coerce")
    raw = raw.dropna(subset=["datetime"]).copy()
    raw["wse"] = pd.to_numeric(raw["wse"], errors="coerce")
    raw["wse_u"] = pd.to_numeric(raw["wse_u"], errors="coerce")
    raw = raw.set_index("datetime").sort_index()

    g = raw["wse"].resample("MS")
    n = g.count()
    mean_cm = g.mean() * 100.0
    median_cm = g.median() * 100.0
    within_std_cm = g.std() * 100.0
    valid = n > 0
    sem_cm = (within_std_cm / np.sqrt(n.where(n > 0))).where(n > 1)
    reported_u_cm = raw["wse_u"].resample("MS").mean() * 100.0

    rows = [
        ("n_monthly_solutions", int(valid.sum())),
        ("date_first", str(raw.index.min().date())),
        ("date_last", str(raw.index.max().date())),
        ("median_samples_per_month", float(n[valid].median())),
        ("mean_samples_per_month", float(n[valid].mean())),
        ("median_within_month_std_cm", float(within_std_cm[n > 1].median())),
        ("median_within_month_sem_cm", float(sem_cm.dropna().median())),
        ("median_reported_wse_u_cm", float(reported_u_cm[reported_u_cm > 0].median()) if (reported_u_cm > 0).any() else float("nan")),
        ("mean_vs_median_max_abs_diff_cm", float((mean_cm - median_cm).abs().max())),
    ]
    # trend sensitivity: mean vs median monthly aggregation (full record, cm/yr)
    proc = pd.read_csv(ATTR_PATH, parse_dates=["date"]).set_index("date")["caspian_level_cm"].dropna()
    def slope_cm_yr(s: pd.Series) -> float:
        t = (s.index - s.index[0]).days.to_numpy() / 365.25
        b = np.polyfit(t, s.to_numpy(), 1)[0]
        return float(b)
    mean_series = mean_cm.dropna()
    median_series = median_cm.dropna()
    rows.append(("trend_monthly_mean_cm_per_year", slope_cm_yr(mean_series)))
    rows.append(("trend_monthly_median_cm_per_year", slope_cm_yr(median_series)))
    rows.append(("trend_processed_file_cm_per_year", slope_cm_yr(proc)))
    rows.append(("corr_processed_vs_dahiti_monthly_mean", float(proc.reindex(mean_series.index).corr(mean_series))))

    df = pd.DataFrame(rows, columns=["metric", "value"])
    df.to_csv(MDIR / "altimetry_dahiti_uncertainty.csv", index=False)
    # store the per-month sem to feed storage uncertainty
    sem_table = pd.DataFrame({"n": n, "mean_cm": mean_cm, "within_std_cm": within_std_cm,
                              "sem_cm": sem_cm, "reported_wse_u_cm": reported_u_cm})
    sem_table.to_csv(MDIR / "altimetry_dahiti_monthly_sem.csv")
    return df, float(sem_cm.dropna().median())


# ----------------------------------------------------------------------------
# 1b. Two-product altimetry cross-validation: DAHITI vs NASA GWM / G-REALM
# ----------------------------------------------------------------------------

def parse_grealm(path: Path) -> pd.Series:
    """Parse NASA GWM / G-REALM 10-day lake file -> monthly WSE (cm, EGM2008).

    Column 3 = date YYYYMMDD; column 15 (0-indexed 14) = target height in the
    EGM2008 datum (m above MSL); missing = 9999.99. Missions include digits in
    their name (JASN1/JASN2/JASN3/SEN6A), so rows are keyed by the 8-digit date.
    """
    rows = []
    for ln in open(path):
        t = ln.split()
        if len(t) >= 16 and t[2].isdigit() and len(t[2]) == 8:
            try:
                d = pd.Timestamp(t[2][:4] + "-" + t[2][4:6] + "-" + t[2][6:8])
                wse = float(t[14])
            except Exception:
                continue
            if wse < 9000:
                rows.append((d, wse))
    g = pd.DataFrame(rows, columns=["date", "wse_m"]).set_index("date").sort_index()
    return (g["wse_m"].resample("MS").mean() * 100.0).rename("grealm_cm")


def altimetry_cross_validation() -> pd.DataFrame | None:
    if not GREALM_PATH.exists():
        print("  [skip] G-REALM file not present:", GREALM_PATH)
        return None
    gm = parse_grealm(GREALM_PATH)
    dh = pd.read_csv(ROOT / "data" / "altimetry" / "caspian_level_monthly.csv",
                     parse_dates=["date"]).set_index("date")["caspian_level_cm"].rename("dahiti_cm")
    both = pd.concat([dh, gm], axis=1).dropna()

    def trend(s: pd.Series) -> float:
        t = (s.index - s.index[0]).days.to_numpy(float) / 365.25
        return float(np.polyfit(t, s.to_numpy(float), 1)[0])

    def desea(s: pd.Series) -> pd.Series:
        return s - s.groupby(s.index.month).transform("mean")

    def detrend(s: pd.Series) -> pd.Series:
        t = (s.index - s.index[0]).days.to_numpy(float) / 365.25
        b, a = np.polyfit(t, s.to_numpy(float), 1)
        return s - (a + b * t)

    r = float(both["dahiti_cm"].corr(both["grealm_cm"]))
    r_an = float(desea(both["dahiti_cm"]).corr(desea(both["grealm_cm"])))
    r_dt = float(detrend(both["dahiti_cm"]).corr(detrend(both["grealm_cm"])))
    diff = both["dahiti_cm"] - both["grealm_cm"]
    bias = float(diff.mean())
    rmsd_raw = float(np.sqrt((diff ** 2).mean()))
    rmsd_de = float(np.sqrt(((diff - bias) ** 2).mean()))
    td, tg = trend(both["dahiti_cm"]), trend(both["grealm_cm"])
    out = pd.DataFrame({
        "metric": ["grealm_product", "grealm_lake_id", "overlap_months", "overlap_start", "overlap_end",
                   "pearson_corr", "deseasonalized_corr", "detrended_corr",
                   "mean_offset_dahiti_minus_grealm_cm",
                   "rmsd_raw_cm", "rmsd_debiased_cm", "dahiti_trend_cm_per_year",
                   "grealm_trend_cm_per_year", "trend_difference_cm_per_year"],
        "value": ["NASA GWM / G-REALM TPJOJS.2.5", "000270", len(both),
                  str(both.index.min().date()), str(both.index.max().date()),
                  round(r, 4), round(r_an, 4), round(r_dt, 4), round(bias, 2), round(rmsd_raw, 2),
                  round(rmsd_de, 2), round(td, 3), round(tg, 3), round(td - tg, 3)],
    })
    out.to_csv(MDIR / "altimetry_two_product_comparison.csv", index=False)
    both.to_csv(MDIR / "altimetry_dahiti_vs_grealm_monthly.csv")
    # figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(9, 6), height_ratios=[3, 1], sharex=True)
        ax[0].plot(both.index, both["dahiti_cm"] / 100, lw=1.0, label="DAHITI (DGFI-TUM)")
        ax[0].plot(both.index, both["grealm_cm"] / 100, lw=1.0, label="G-REALM / NASA GWM")
        ax[0].set_ylabel("Caspian level (m, EGM2008)")
        ax[0].legend(loc="lower left", fontsize=9)
        ax[0].set_title(f"Two altimetry processing chains: detrended r={r_dt:.4f}, RMSD={rmsd_de:.1f} cm, "
                        f"trend diff={td-tg:+.2f} cm/yr")
        ax[1].plot(both.index, (diff - bias), lw=0.8, color="gray")
        ax[1].axhline(0, color="k", lw=0.6)
        ax[1].set_ylabel("DAHITI-G-REALM\n(de-biased, cm)")
        fig.tight_layout()
        fig.savefig(MDIR / "altimetry_dahiti_vs_grealm.png", dpi=130)
        plt.close(fig)
    except Exception as exc:
        print("  [warn] figure skipped:", exc)
    return out


# ----------------------------------------------------------------------------
# 1d. Third-product altimetry cross-validation: DAHITI vs Hydroweb (C3S LWL)
# ----------------------------------------------------------------------------

def load_hydroweb_monthly() -> pd.Series | None:
    files = sorted(HYDROWEB_DIR.glob("C3S_LWL_*CASPIAN*.nc"))
    if not files:
        return None
    import xarray as xr
    ds = xr.open_dataset(files[0])
    s = ds["water_surface_height_above_reference_datum"].squeeze().to_series().dropna()
    return (s.resample("MS").mean() * 100.0).rename("hydroweb_cm")


def altimetry_hydroweb_comparison() -> pd.DataFrame | None:
    """DAHITI vs Hydroweb-chain (C3S Lake Water Level v5.0, LEGOS/CLS) Caspian level.

    Reports correlation with significance (raw and with an effective sample size
    corrected for lag-1 autocorrelation, Bretherton et al. 1999), the standard
    deviation of the difference series, RMSD, and trends, both over the full
    overlap and split at 2010 (the two chains share missions before ~2010 and
    diverge in mission mix afterwards).
    """
    hw = load_hydroweb_monthly()
    if hw is None:
        print("  [skip] Hydroweb / C3S LWL file not present:", HYDROWEB_DIR)
        return None
    from scipy import stats as sstats
    dh = pd.read_csv(ROOT / "data" / "altimetry" / "caspian_level_monthly.csv",
                     parse_dates=["date"]).set_index("date")["caspian_level_cm"].rename("dahiti_cm")
    both = pd.concat([dh, hw], axis=1).dropna()

    def trend(s: pd.Series) -> float:
        t = (s.index - s.index[0]).days.to_numpy(float) / 365.25
        return float(np.polyfit(t, s.to_numpy(float), 1)[0])

    def detrend(s: pd.Series) -> pd.Series:
        t = (s.index - s.index[0]).days.to_numpy(float) / 365.25
        b, a = np.polyfit(t, s.to_numpy(float), 1)
        return s - (a + b * t)

    def stats_block(sub: pd.DataFrame, label: str) -> dict:
        d, h = sub["dahiti_cm"], sub["hydroweb_cm"]
        r, p = sstats.pearsonr(d, h)
        dd, hd = detrend(d), detrend(h)
        r_dt = float(dd.corr(hd))
        rd1 = float(dd.autocorr(1))
        rh1 = float(hd.autocorr(1))
        n = len(sub)
        n_eff = max(3.0, n * (1 - rd1 * rh1) / (1 + rd1 * rh1))
        tstat = r_dt * math.sqrt((n_eff - 2) / max(1e-12, 1 - r_dt ** 2))
        p_eff = float(2 * sstats.t.sf(abs(tstat), n_eff - 2))
        diff = d - h
        return {
            "window": label, "n_months": n,
            "start": str(sub.index.min().date()), "end": str(sub.index.max().date()),
            "pearson_r": round(float(r), 4), "p_value": float(p),
            "n_eff_lag1": round(n_eff, 1), "p_value_n_eff": p_eff,
            "detrended_r": round(r_dt, 4),
            "detrended_p_value_n_eff": p_eff,
            "mean_offset_cm": round(float(diff.mean()), 2),
            "sd_of_difference_cm": round(float(diff.std(ddof=1)), 2),
            "rmsd_debiased_cm": round(float(np.sqrt(((diff - diff.mean()) ** 2).mean())), 2),
            "dahiti_trend_cm_per_year": round(trend(d), 3),
            "hydroweb_trend_cm_per_year": round(trend(h), 3),
            "trend_difference_cm_per_year": round(trend(d) - trend(h), 3),
        }

    rows = [stats_block(both, "full_overlap"),
            stats_block(both.loc[:"2009-12-01"], "pre_2010"),
            stats_block(both.loc["2010-01-01":], "2010_onward")]
    out = pd.DataFrame(rows)
    out.to_csv(MDIR / "altimetry_dahiti_vs_hydroweb.csv", index=False)
    both.to_csv(MDIR / "altimetry_dahiti_vs_hydroweb_monthly.csv")

    # three-product supplementary figure (DAHITI, G-REALM, Hydroweb)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        gm = parse_grealm(GREALM_PATH) if GREALM_PATH.exists() else None
        fig, ax = plt.subplots(2, 1, figsize=(9, 6.4), height_ratios=[3, 1.4], sharex=True)
        ax[0].plot(dh.index, dh / 100, lw=1.1, label="DAHITI (DGFI-TUM)")
        if gm is not None:
            off_g = float((dh - gm).dropna().mean())
            ax[0].plot(gm.index, (gm + off_g) / 100, lw=0.9, alpha=0.85,
                       label="NASA GWM / G-REALM (offset removed)")
        off_h = float((dh - hw).dropna().mean())
        ax[0].plot(hw.index, (hw + off_h) / 100, lw=0.9, alpha=0.85,
                   label="Hydroweb chain / C3S LWL v5.0 (offset removed)")
        ax[0].set_ylabel("Caspian level (m, EGM2008)")
        ax[0].legend(loc="lower left", fontsize=8)
        fo = rows[0]
        ax[0].set_title("Three independent altimetry products; DAHITI vs Hydroweb: "
                        f"r={fo['pearson_r']:.4f}, SD(diff)={fo['sd_of_difference_cm']:.1f} cm, "
                        f"trend diff={fo['trend_difference_cm_per_year']:+.2f} cm/yr", fontsize=10)
        dhw = (both["dahiti_cm"] - both["hydroweb_cm"])
        ax[1].plot(dhw.index, dhw - dhw.mean(), lw=0.8, color="tab:orange",
                   label="DAHITI − Hydroweb (de-biased)")
        if gm is not None:
            dgr = (dh - gm).dropna()
            ax[1].plot(dgr.index, dgr - dgr.mean(), lw=0.8, color="tab:gray", alpha=0.7,
                       label="DAHITI − G-REALM (de-biased)")
        ax[1].axhline(0, color="k", lw=0.6)
        ax[1].legend(loc="upper left", fontsize=8)
        ax[1].set_ylabel("difference (cm)")
        fig.tight_layout()
        fig.savefig(MDIR / "altimetry_three_product_comparison.png", dpi=130)
        plt.close(fig)
    except Exception as exc:
        print("  [warn] figure skipped:", exc)
    return out


# ----------------------------------------------------------------------------
# 1c. External validation: our trend over windows used by published studies
# ----------------------------------------------------------------------------

def external_trend_comparison() -> pd.DataFrame:
    """Compute our DAHITI level trend over the exact windows reported by recent
    published altimetry studies, for an apples-to-apples comparison."""
    lvl = pd.read_csv(ROOT / "data" / "altimetry" / "caspian_level_monthly.csv",
                      parse_dates=["date"]).set_index("date")["caspian_level_cm"].dropna()

    def trend(a: str, b: str) -> tuple[float, int]:
        s = lvl.loc[a:b]
        t = (s.index - s.index[0]).days.to_numpy(float) / 365.25
        return float(np.polyfit(t, s.to_numpy(float), 1)[0]), len(s)

    windows = [
        ("Chen, Cazenave & Wang (2023), Remote Sensing — Hydroweb", "1993-01-01", "2021-12-01", -5.37, 0.11),
        ("Chen, Wilson & Seo (2024), IEEE JSTARS — altimetry", "2002-04-01", "2020-12-01", -7.55, 0.17),
    ]
    rows = []
    for label, a, b, pub, pub_sd in windows:
        sl, n = trend(a, b)
        rows.append({"study_window": label, "start": a[:7], "end": b[:7], "n_months": n,
                     "our_trend_cm_per_year": round(sl, 2),
                     "published_trend_cm_per_year": pub, "published_sd": pub_sd,
                     "difference_cm_per_year": round(sl - pub, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "external_trend_comparison.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# 2. Change-point validation of the analysis epochs
# ----------------------------------------------------------------------------

def changepoint_epochs() -> pd.DataFrame:
    import ruptures as rpt
    attr = pd.read_csv(ATTR_PATH, parse_dates=["date"]).set_index("date")
    lvl = attr["caspian_level_cm"].dropna()
    ann = lvl.groupby(lvl.index.year).mean()
    ann = ann.loc[1993:2025]
    yrs = ann.index.to_numpy()
    y = ann.to_numpy()
    t = np.arange(len(y), dtype=float)
    sig = np.c_[y.reshape(-1, 1), np.column_stack([t, np.ones_like(t)])]

    rows = []
    for nb in (2, 3, 4):
        bk = rpt.Dynp(model="linear", min_size=3, jump=1).fit(sig).predict(n_bkps=nb)[:-1]
        rows.append({"method": f"Dynp piecewise-linear, n_bkps={nb}",
                     "break_years": ",".join(str(int(yrs[b])) for b in bk)})
    for pen in (400, 800):
        bk = rpt.Pelt(model="linear", min_size=3, jump=1).fit(sig).predict(pen=pen)[:-1]
        rows.append({"method": f"PELT piecewise-linear, pen={pen}",
                     "break_years": ",".join(str(int(yrs[b])) for b in bk)})
    # rate (annual first-difference) mean-shift
    rate = np.diff(y)
    ryrs = yrs[1:]
    for nb in (2, 3):
        bk = rpt.Dynp(model="l2", min_size=2, jump=1).fit(rate.reshape(-1, 1)).predict(n_bkps=nb)[:-1]
        rows.append({"method": f"Dynp rate mean-shift, n_bkps={nb}",
                     "break_years": ",".join(str(int(ryrs[b])) for b in bk)})
    rows.append({"method": "ADOPTED EPOCH BOUNDARIES", "break_years": "2003,2011,2018"})

    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "epoch_changepoint_validation.csv", index=False)

    # per-segment Sen slope using adopted epochs (annual, cm/yr)
    seg_rows = []
    for label, y0, y1 in PERIODS:
        s = ann.loc[y0:y1]
        if len(s) >= 3:
            tt = (s.index - s.index[0]).to_numpy(float)
            slope = np.polyfit(tt, s.to_numpy(), 1)[0]
            seg_rows.append({"period": label, "n_years": len(s),
                             "annual_mean_slope_cm_per_year": float(slope)})
    pd.DataFrame(seg_rows).to_csv(MDIR / "epoch_segment_slopes_annual.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# 2b. Cross-series change-point analysis (level forms + forcing terms)
# ----------------------------------------------------------------------------

def _pettitt(x: np.ndarray, block_size: int = 1, n_perm: int = 1999,
             seed: int = 42) -> tuple[int, float, float]:
    """Pettitt statistic with a dependence-preserving block-permutation p-value.

    Returns the break index, block-permutation p-value, and the conventional iid
    approximation for auditability.  Contiguous blocks are permuted under the
    null so seasonal/persistent correlation is not treated as independent data.
    """
    from scipy.stats import rankdata
    x = np.asarray(x, float)
    n = len(x)
    r = rankdata(x)
    u = 2.0 * np.cumsum(r) - (np.arange(1, n + 1)) * (n + 1)
    k_idx = int(np.argmax(np.abs(u[:-1])))
    k = float(np.abs(u[k_idx]))
    p_iid = min(1.0, 2.0 * math.exp(-6.0 * k * k / (n ** 3 + n ** 2)))
    if n_perm <= 0 or block_size <= 1:
        return k_idx, p_iid, p_iid
    blocks = [x[i:min(i + block_size, n)] for i in range(0, n, block_size)]
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        xp = np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])
        rp = rankdata(xp)
        up = 2.0 * np.cumsum(rp) - (np.arange(1, n + 1)) * (n + 1)
        exceed += float(np.max(np.abs(up[:-1]))) >= k
    p_block = (exceed + 1.0) / (n_perm + 1.0)
    return k_idx, float(p_block), float(p_iid)


def _piecewise_linear_bic(y: np.ndarray, breaks: list[int]) -> float:
    """BIC of independent linear segments with the given break indices."""
    n = len(y)
    t = np.arange(n, dtype=float)
    edges = [0] + list(breaks) + [n]
    rss = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        seg_t, seg_y = t[a:b], y[a:b]
        pred = np.polyval(np.polyfit(seg_t, seg_y, 1), seg_t)
        rss += float(np.sum((seg_y - pred) ** 2))
    n_params = 2 * (len(breaks) + 1) + len(breaks)
    return n * math.log(max(rss, 1e-12) / n) + n_params * math.log(n)


def changepoint_cross_series() -> pd.DataFrame:
    """Same change-point diagnostic applied to the sea-level series (raw monthly,
    deseasonalized monthly, annual mean) and to the key forcing terms (Volga
    inflow, non-Volga inflow, over-sea P-E).

    Methods: piecewise-linear segmentation (ruptures Dynp) at fixed numbers of
    breaks with a BIC-selected break count, plus the Pettitt nonparametric
    mean-shift test. Concordant break dates across sea level and forcings
    support a real hydrological regime shift rather than a fitting artifact.
    """
    import ruptures as rpt
    attr = pd.read_csv(ATTR_PATH, parse_dates=["date"]).set_index("date")

    def desea(s: pd.Series) -> pd.Series:
        return s - s.groupby(s.index.month).transform("mean")

    variables = {
        "sea_level_cm": (attr["caspian_level_cm"].dropna(), "mean"),
        "volga_inflow_km3": (attr["inflow_volga_km3_best"].dropna(), "sum"),
        "nonvolga_inflow_km3": (attr["estimated_nonvolga_inflow_km3"].dropna(), "sum"),
        "sea_pe_km3": (attr["pe_sea_km3"].dropna(), "sum"),
    }

    rows = []
    primary = {}
    for vname, (s, annual_how) in variables.items():
        ann = s.groupby(s.index.year).agg(annual_how)
        counts = s.groupby(s.index.year).count()
        ann = ann[counts >= 12]
        forms = {
            "monthly_raw": s,
            "monthly_deseasonalized": desea(s),
            "annual": ann,
        }
        for fname, fs in forms.items():
            y = fs.to_numpy(float)
            n = len(y)
            monthly = fname.startswith("monthly")
            min_size = 24 if monthly else 3

            def label(i: int) -> str:
                if monthly:
                    d = fs.index[min(i, n - 1)]
                    return f"{d.year}-{d.month:02d}"
                return str(int(fs.index[min(i, n - 1)]))

            t = np.arange(n, dtype=float)
            sig = np.c_[y.reshape(-1, 1), np.column_stack([t, np.ones_like(t)])]
            algo = rpt.Dynp(model="linear", min_size=min_size, jump=1).fit(sig)
            bics = {0: _piecewise_linear_bic(y, [])}
            bk_sets = {0: []}
            for nb in (1, 2, 3):
                if n < (nb + 1) * min_size + 1:
                    continue
                bk = algo.predict(n_bkps=nb)[:-1]
                bk_sets[nb] = bk
                bics[nb] = _piecewise_linear_bic(y, bk)
                rows.append({"variable": vname, "series_form": fname, "n": n,
                             "method": f"piecewise-linear (Dynp), n_bkps={nb}",
                             "break_dates": ",".join(label(b) for b in bk),
                             "detail": f"BIC={bics[nb]:.1f}"})
            nb_star = min(bics, key=bics.get)
            rows.append({"variable": vname, "series_form": fname, "n": n,
                         "method": "piecewise-linear, BIC-selected",
                         "break_dates": ",".join(label(b) for b in bk_sets[nb_star]) or "none",
                         "detail": f"selected n_bkps={nb_star}"})
            if nb_star:
                primary[(vname, fname)] = [label(b) for b in bk_sets[nb_star]]

            block_size = 24 if monthly else 3
            ki, p, p_iid = _pettitt(y, block_size=block_size)
            rows.append({"variable": vname, "series_form": fname, "n": n,
                         "method": "Pettitt mean-shift (block permutation)",
                         "break_dates": label(ki + 1),
                         "detail": f"p_block={p:.3g}; p_iid={p_iid:.2e}; block={block_size}"})

    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "changepoint_cross_series.csv", index=False)

    # summary figure: annual series + BIC-selected breaks (annual solid,
    # deseasonalized-monthly dashed)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        titles = {
            "sea_level_cm": "Sea level (annual mean, cm)",
            "volga_inflow_km3": "Volga inflow (annual, km³)",
            "nonvolga_inflow_km3": "Non-Volga inflow (annual, km³)",
            "sea_pe_km3": "Over-sea P−E (annual, km³)",
        }
        fig, axes = plt.subplots(4, 1, figsize=(9, 10.5), sharex=True)
        for ax, (vname, (s, annual_how)) in zip(axes, variables.items()):
            ann = s.groupby(s.index.year).agg(annual_how)
            counts = s.groupby(s.index.year).count()
            ann = ann[counts >= 12]
            ax.plot(ann.index, ann.to_numpy(), "-o", ms=3, lw=1.2, color="tab:blue")
            for src, style in (("annual", "-"), ("monthly_deseasonalized", "--")):
                for b in primary.get((vname, src), []):
                    yr = float(b.split("-")[0]) + (float(b.split("-")[1]) - 1) / 12 if "-" in b else float(b)
                    ax.axvline(yr, color="tab:red" if src == "annual" else "tab:gray",
                               ls=style, lw=1.1, alpha=0.85)
            ax.set_title(titles[vname], fontsize=10, loc="left")
            ax.grid(alpha=0.25)
        for yr in (2003, 2011, 2018):
            for ax in axes:
                ax.axvline(yr, color="tab:green", ls=":", lw=0.9, alpha=0.6)
        axes[-1].set_xlabel("year  (red solid: annual breaks; gray dashed: deseasonalized-monthly breaks; "
                            "green dotted: adopted epoch boundaries)")
        fig.tight_layout()
        fig.savefig(MDIR / "changepoint_cross_series.png", dpi=130)
        plt.close(fig)
    except Exception as exc:
        print("  [warn] figure skipped:", exc)
    return df


# ----------------------------------------------------------------------------
# 2c. Volga splice-artifact validation (observed / continuous proxy / composite)
# ----------------------------------------------------------------------------

def volga_splice_validation() -> pd.DataFrame:
    """Show that the ~2009 Volga mean shift is not an artifact of the 2010-12
    observation-to-proxy transition.

    The same change-point diagnostics (Pettitt; BIC-selected piecewise-linear on
    annual sums) are applied separately to (a) the fully observed GRDC Volgograd
    series (1879-2010), (b) the calibrated ERA5-Land proxy applied continuously
    (1979-2025; contains no observation-proxy transition by construction), and
    (c) the composite series used in the attribution. Agreement of (b) and (c),
    and the absence of any step between observations and proxy in the final
    overlap years, rule out a splice artifact.
    """
    raw = pd.read_csv(ROOT / "data" / "discharge" / "volga_discharge_monthly.csv",
                      parse_dates=["date"]).set_index("date")
    days = raw.index.days_in_month
    obs = (raw["volga_discharge_m3s"] * days * 86400.0 * 1e-9).rename("obs_km3")

    master = pd.read_csv(MASTER_PATH, parse_dates=["date"]).set_index("date")
    proxy = master["inflow_volga_km3_calibrated_proxy"].dropna()
    comp = master["inflow_volga_km3_best"].dropna()

    def annual(s: pd.Series) -> pd.Series:
        a = s.groupby(s.index.year).sum()
        n = s.groupby(s.index.year).count()
        return a[n >= 12]

    series = {
        "observed_full_1879-2010": annual(obs),
        "observed_1938-2010": annual(obs).loc[1938:2010],
        "observed_1979-2010": annual(obs).loc[1979:2010],
        "calibrated_proxy_1979-2025": annual(proxy).loc[1979:2025],
        "calibrated_proxy_1993-2025": annual(proxy).loc[1993:2025],
        "composite_1979-2025": annual(comp).loc[1979:2025],
        "composite_1993-2025": annual(comp).loc[1993:2025],
    }
    import ruptures as rpt
    rows = []
    for name, ann in series.items():
        y = ann.to_numpy(float)
        n = len(y)
        ki, p, p_iid = _pettitt(y, block_size=3)
        rec = {"series": name, "n_years": n,
               "pettitt_break_year": int(ann.index[min(ki + 1, n - 1)]),
               "pettitt_p_block": p, "pettitt_p_iid": p_iid,
               "mean_before": float(y[:ki + 1].mean()), "mean_after": float(y[ki + 1:].mean())}
        t = np.arange(n, dtype=float)
        sig = np.c_[y.reshape(-1, 1), np.column_stack([t, np.ones_like(t)])]
        algo = rpt.Dynp(model="linear", min_size=3, jump=1).fit(sig)
        bics = {0: _piecewise_linear_bic(y, [])}
        bk_sets = {0: []}
        for nb in (1, 2, 3):
            if n < (nb + 1) * 3 + 1:
                continue
            bk = algo.predict(n_bkps=nb)[:-1]
            bk_sets[nb] = bk
            bics[nb] = _piecewise_linear_bic(y, bk)
        nb_star = min(bics, key=bics.get)
        rec["bic_selected_breaks"] = ",".join(str(int(ann.index[b])) for b in bk_sets[nb_star]) or "none"
        rows.append(rec)

    # splice-step diagnostic: observed minus calibrated proxy in the final overlap years
    ov = pd.concat([annual(obs), annual(proxy)], axis=1, keys=["obs", "proxy"]).dropna()
    tail = ov.loc[2005:2010]
    step = float((tail["obs"] - tail["proxy"]).mean())
    r_ann = float(ov["obs"].corr(ov["proxy"]))
    rows.append({"series": "OVERLAP_DIAGNOSTIC", "n_years": len(ov),
                 "pettitt_break_year": -1, "pettitt_p_block": np.nan,
                 "pettitt_p_iid": np.nan,
                 "mean_before": np.nan, "mean_after": np.nan,
                 "bic_selected_breaks": f"annual r(obs,proxy)={r_ann:.3f}; "
                                        f"mean(obs-proxy) 2005-2010={step:+.1f} km3/yr"})
    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "volga_splice_validation.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.6))
        ao, ap, ac = annual(obs), annual(proxy), annual(comp)
        ao = ao.reindex(range(int(ao.index.min()), int(ao.index.max()) + 1))
        ax.plot(ao.index, ao.to_numpy(), lw=1.2, color="tab:blue",
                label="Observed (GRDC Volgograd Power Plant, to 2010)")
        ax.plot(ap.index, ap.to_numpy(), lw=1.2, color="tab:orange", alpha=0.9,
                label="Calibrated ERA5-Land proxy (continuous, no splice)")
        ax.plot(ac.loc[2011:].index, ac.loc[2011:].to_numpy(), lw=1.0, color="k", ls=":",
                label="Composite (= proxy after 2010)")
        pett = df[df.series == "calibrated_proxy_1993-2025"].iloc[0]
        ax.axvline(pett.pettitt_break_year, color="tab:red", lw=1.2,
                   label=f"Pettitt break, proxy-only series ({int(pett.pettitt_break_year)})")
        ax.axvline(2010.5, color="gray", lw=0.9, ls="--", label="Observation-proxy transition (2010/2011)")
        ax.set_xlim(1935, 2026)
        ax.set_ylabel("Volga inflow (km³ yr⁻¹)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(MDIR / "volga_splice_validation.png", dpi=130)
        plt.close(fig)
    except Exception as exc:
        print("  [warn] figure skipped:", exc)
    return df


# ----------------------------------------------------------------------------
# 3. Runoff-proxy calibration metrics beyond R^2  (+ temporal hold-out)
# ----------------------------------------------------------------------------

def calibration_metrics() -> pd.DataFrame:
    master = pd.read_csv(MASTER_PATH, parse_dates=["date"]).set_index("date")
    rows = []
    holdout_rows = []
    for basin, (obs_col, proxy_col) in CALIB_PAIRS.items():
        if obs_col not in master.columns or proxy_col not in master.columns:
            rows.append({"basin": basin, "status": "missing_columns"})
            continue
        pair = master[[obs_col, proxy_col]].dropna()
        if len(pair) < 24 or pair[proxy_col].std() == 0:
            rows.append({"basin": basin, "status": "insufficient_overlap", "n": len(pair)})
            continue
        x = pair[proxy_col].to_numpy(float)
        yv = pair[obs_col].to_numpy(float)
        slope, intercept = np.polyfit(x, yv, 1)
        pred = np.clip(intercept + slope * x, 0, None)
        m = metrics(yv, pred)
        rows.append({"basin": basin, "status": "fitted", "n": len(pair),
                     "overlap_first": str(pair.index.min().date()),
                     "overlap_last": str(pair.index.max().date()),
                     "slope": float(slope), "intercept": float(intercept),
                     "obs_mean_km3_month": float(yv.mean()), **m})
        # temporal hold-out: fit first 70%, validate last 30%
        k = int(round(0.7 * len(pair)))
        if k >= 12 and (len(pair) - k) >= 6:
            xtr, ytr = x[:k], yv[:k]
            xte, yte = x[k:], yv[k:]
            s2, i2 = np.polyfit(xtr, ytr, 1)
            pte = np.clip(i2 + s2 * xte, 0, None)
            mv = metrics(yte, pte)
            holdout_rows.append({"basin": basin, "n_train": k, "n_test": len(xte),
                                 "train_last": str(pair.index[k - 1].date()),
                                 "test_first": str(pair.index[k].date()),
                                 "val_rmse": mv["rmse"], "val_mae": mv["mae"],
                                 "val_bias": mv["bias"], "val_nse": mv["nse"],
                                 "val_kge": mv["kge"], "val_r2": mv["r2"]})
    cal = pd.DataFrame(rows)
    cal.to_csv(MDIR / "calibration_metrics_full.csv", index=False)
    ho = pd.DataFrame(holdout_rows)
    ho.to_csv(MDIR / "calibration_holdout_validation.csv", index=False)
    return cal, ho


# ----------------------------------------------------------------------------
# 3b. Calibration lag test (justify the zero-lag calibration choice)
# ----------------------------------------------------------------------------

def calibration_lag_test(max_lag: int = 3) -> pd.DataFrame:
    """Test whether a routing lag improves the runoff-proxy -> discharge fit.

    For each basin and lag k in 0..max_lag, align observed discharge at month t
    with the runoff proxy from k months earlier (proxy.shift(k)), refit OLS, and
    score by NSE. A lag is only preferred over the parsimonious zero-lag model if
    it improves NSE by more than a small threshold (0.02).
    """
    master = pd.read_csv(MASTER_PATH, parse_dates=["date"]).set_index("date")
    rows = []
    for basin, (obs_col, proxy_col) in CALIB_PAIRS.items():
        if obs_col not in master.columns or proxy_col not in master.columns:
            continue
        best = None
        lag0 = None
        for k in range(0, max_lag + 1):
            pair = pd.concat([master[obs_col], master[proxy_col].shift(k)], axis=1).dropna()
            pair.columns = ["obs", "proxy"]
            if len(pair) < 24 or pair["proxy"].std() == 0:
                continue
            x = pair["proxy"].to_numpy(float)
            y = pair["obs"].to_numpy(float)
            slope, intercept = np.polyfit(x, y, 1)
            pred = np.clip(intercept + slope * x, 0, None)
            m = metrics(y, pred)
            rec = {"basin": basin, "lag_months": k, "n": len(pair),
                   "r": m["r"], "nse": m["nse"], "rmse": m["rmse"]}
            if k == 0:
                lag0 = rec
            if best is None or m["nse"] > best["nse"]:
                best = rec
        if lag0 is None:
            continue
        delta = best["nse"] - lag0["nse"]
        recommend = 0 if (best["lag_months"] == 0 or delta < 0.02) else best["lag_months"]
        rows.append({
            "basin": basin, "lag0_r": lag0["r"], "lag0_nse": lag0["nse"],
            "best_lag_months": best["lag_months"], "best_r": best["r"], "best_nse": best["nse"],
            "delta_nse_best_vs_lag0": delta, "recommended_lag": recommend,
            "verdict": "zero-lag adequate" if recommend == 0 else f"prefer lag {recommend}",
        })
    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "calibration_lag_test.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# 4. GEBCO hypsometry validation vs published area/volume
# ----------------------------------------------------------------------------

def hypsometry_validation() -> pd.DataFrame:
    hyp = pd.read_csv(HYPS_MONTHLY_PATH, parse_dates=["date"]).set_index("date")
    gebco_area_med = float(hyp["caspian_area_km2"].median())
    gebco_vol_med = float(hyp["caspian_volume_km3"].median())
    gebco_area_1993 = float(hyp["caspian_area_km2"].iloc[0])
    # published references
    pub = {
        "HydroLAKES (polygon, this study mask)": dict(area_km2=377001.91, vol_km3=75600.0),
        "Literature consensus (e.g. CASPAS/UNEP)": dict(area_km2=371000.0, vol_km3=78200.0),
        "Kosarev (2005)": dict(area_km2=392600.0, vol_km3=78648.0),
    }
    rows = []
    for name, v in pub.items():
        rows.append({
            "reference": name,
            "published_area_km2": v["area_km2"],
            "gebco_median_area_km2": gebco_area_med,
            "area_rel_diff_pct": 100 * (gebco_area_med - v["area_km2"]) / v["area_km2"],
            "published_volume_km3": v["vol_km3"],
            "gebco_median_volume_km3": gebco_vol_med,
            "volume_rel_diff_pct": 100 * (gebco_vol_med - v["vol_km3"]) / v["vol_km3"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "hypsometry_validation_vs_published.csv", index=False)
    return df, gebco_area_med


# ----------------------------------------------------------------------------
# 5. Level-trend confidence intervals (OLS-HAC, Theil-Sen, Mann-Kendall)
# ----------------------------------------------------------------------------

def trend_confidence() -> pd.DataFrame:
    import statsmodels.api as sm
    from scipy import stats as sstats
    import pymannkendall as mk
    attr = pd.read_csv(ATTR_PATH, parse_dates=["date"]).set_index("date")
    lvl = attr["caspian_level_cm"].dropna()

    def ols_hac(s: pd.Series) -> tuple[float, float, float]:
        t = (s.index - s.index[0]).days.to_numpy(float) / 365.25
        X = sm.add_constant(t)
        # Newey-West HAC, 12-month lag for monthly autocorrelation
        res = sm.OLS(s.to_numpy(float), X).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        slope = float(res.params[1])
        ci = res.conf_int(alpha=0.05)[1]
        return slope, float(ci[0]), float(ci[1])

    def theilsen(s: pd.Series) -> tuple[float, float, float]:
        t = (s.index - s.index[0]).days.to_numpy(float) / 365.25
        r = sstats.theilslopes(s.to_numpy(float), t, 0.95)
        return float(r[0]), float(r[2]), float(r[3])

    rows = []
    segments = [("full_record", lvl)]
    for label, y0, y1 in PERIODS:
        segments.append((label, lvl.loc[f"{y0}-01-01":f"{y1}-12-01"]))
    for label, s in segments:
        s = s.dropna()
        if len(s) < 12:
            continue
        b, lo, hi = ols_hac(s)
        ts, tlo, thi = theilsen(s)
        mkr = mk.hamed_rao_modification_test(s.to_numpy(float))
        smk = mk.seasonal_test(s.to_numpy(float), period=12)
        ann = s.groupby(s.index.year).mean()
        amk = mk.original_test(ann.to_numpy(float)) if len(ann) >= 8 else None
        rows.append({
            "segment": label, "n_months": len(s),
            "ols_slope_cm_per_year": b, "ols_ci95_low": lo, "ols_ci95_high": hi,
            "theilsen_slope_cm_per_year": ts, "theilsen_ci95_low": tlo, "theilsen_ci95_high": thi,
            "mk_trend": mkr.trend, "mk_p_value": float(mkr.p),
            "mk_sen_slope_cm_per_year": float(mkr.slope) * 12.0,
            "seasonal_mk_trend": smk.trend, "seasonal_mk_p_value": float(smk.p),
            # pymannkendall.seasonal_test returns slope per complete seasonal
            # cycle (one year here), unlike the monthly Hamed-Rao slope.
            "seasonal_mk_slope_cm_per_year": float(smk.slope),
            "annual_mk_trend": amk.trend if amk else "",
            "annual_mk_p_value": float(amk.p) if amk else np.nan,
        })
    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "level_trend_confidence_intervals.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# 6. Component + propagated residual uncertainty (root-sum-square)
# ----------------------------------------------------------------------------

def uncertainty_propagation(calib: pd.DataFrame, sem_cm: float, gebco_area_med: float) -> pd.DataFrame:
    """Annualized per-period component uncertainty and RSS residual uncertainty.

    Uncertainty model (documented, order-of-magnitude 1-sigma):
      storage change  sigma_dS = RSS( altimetry-endpoint term, hypsometric-fraction term )
        - altimetry endpoint:  A * sem_level * sqrt(2) / years     (level error at 2 endpoints)
        - hypsometric/datum:   f_hyps * |dS_annual|  with f_hyps = 0.03
      sea P-E         sigma_PE = f_PE * |PE_annual|,  f_PE = 0.15  (ERA5 reanalysis P,E spread)
      river inflow    sigma_R  = RSS over basins of per-basin annual inflow uncertainty:
        - observed month basin:        f_obs * annual_basin   (f_obs = 0.08, GRDC gauging)
        - calibrated-proxy basin:      calibration RMSE[km3/mo] * 12  (systematic-leaning bound)
        - raw-proxy basin:             f_raw * annual_basin   (f_raw = 0.50)
      residual        sigma_resid = RSS(sigma_dS, sigma_PE, sigma_R)
    """
    f_hyps, f_PE, f_obs, f_raw = 0.03, 0.15, 0.08, 0.50
    attr = pd.read_csv(ATTR_PATH, parse_dates=["date"]).set_index("date")
    cal_rmse = {r["basin"]: r.get("rmse", np.nan) for _, r in calib.iterrows() if r.get("status") == "fitted"}

    rows = []
    for label, y0, y1 in PERIODS:
        sub = attr.loc[f"{y0}-01-01":f"{y1}-12-01"]
        years = len(sub) / 12.0
        # annualized component values
        dS = sub["caspian_storage_change_km3"].sum(min_count=len(sub)) / years
        PE = sub["pe_sea_km3"].sum(min_count=len(sub)) / years
        R = sub["estimated_river_inflow_km3"].sum(min_count=len(sub)) / years
        resid = sub["water_balance_residual_km3"].sum(min_count=len(sub)) / years

        # sigma_dS
        sem_level_m = (sem_cm or 1.0) / 100.0
        alt_endpoint_vol = gebco_area_med * sem_level_m * 1e-3 * math.sqrt(2)  # km3 (A[km2]*m*1e-3)
        sig_dS = math.sqrt((alt_endpoint_vol / years) ** 2 + (f_hyps * abs(dS)) ** 2)
        # sigma_PE
        sig_PE = f_PE * abs(PE)
        # sigma_R: per basin
        per_basin_var = 0.0
        for best_col, basin in INFLOW_BEST_TO_CALIB.items():
            if best_col not in sub.columns:
                continue
            annual_basin = sub[best_col].sum(min_count=len(sub)) / years
            src_col = f"inflow_{basin}_source"
            src = sub[src_col] if src_col in sub.columns else pd.Series(index=sub.index, dtype=object)
            mode = src.dropna().mode()
            mode = mode.iloc[0] if len(mode) else ""
            if basin in ("atrek", "emba") or mode == "raw_proxy":
                sig_b = f_raw * abs(annual_basin)
            elif mode == "calibrated_proxy" and basin in cal_rmse and np.isfinite(cal_rmse[basin]):
                sig_b = cal_rmse[basin] * 12.0  # systematic-leaning annual bound
            else:  # observed (or fallback)
                sig_b = f_obs * abs(annual_basin)
            per_basin_var += sig_b ** 2
        sig_R = math.sqrt(per_basin_var)
        sig_resid = math.sqrt(sig_dS ** 2 + sig_PE ** 2 + sig_R ** 2)
        rows.append({
            "period": label,
            "storage_change_km3_year": dS, "sigma_storage_km3_year": sig_dS,
            "sea_pe_km3_year": PE, "sigma_pe_km3_year": sig_PE,
            "river_inflow_km3_year": R, "sigma_river_km3_year": sig_R,
            "residual_km3_year": resid, "sigma_residual_km3_year": sig_resid,
            "residual_within_1sigma": bool(abs(resid) <= sig_resid),
            "residual_over_sigma": abs(resid) / sig_resid if sig_resid else np.nan,
        })
    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "component_uncertainty_propagation.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# 7. Period-mean confidence intervals from interannual variability
# ----------------------------------------------------------------------------

def period_mean_cis() -> pd.DataFrame:
    from scipy import stats as sstats
    attr = pd.read_csv(ATTR_PATH, parse_dates=["date"]).set_index("date")
    comps = {
        "storage_change": "caspian_storage_change_km3",
        "sea_pe": "pe_sea_km3",
        "river_inflow": "estimated_river_inflow_km3",
        "volga_inflow": "inflow_volga_km3_best",
        "residual": "water_balance_residual_km3",
    }
    rows = []
    for label, y0, y1 in PERIODS:
        sub = attr.loc[f"{y0}-01-01":f"{y1}-12-01"]
        for cname, col in comps.items():
            if col not in sub.columns:
                continue
            annual = sub[col].groupby(sub.index.year).sum(min_count=12).dropna()
            n = len(annual)
            mean = float(annual.mean())
            sd = float(annual.std(ddof=1)) if n > 1 else float("nan")
            if n > 1:
                tcrit = sstats.t.ppf(0.975, n - 1)
                half = tcrit * sd / math.sqrt(n)
            else:
                half = float("nan")
            rows.append({"period": label, "component": cname, "n_years": n,
                         "mean_km3_year": mean, "sd_km3_year": sd,
                         "ci95_low": mean - half, "ci95_high": mean + half})
    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "period_mean_confidence_intervals.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# 7b. Uncertainty of recent-vs-baseline period differences (Welch)
# ----------------------------------------------------------------------------

def period_difference_uncertainty() -> pd.DataFrame:
    """95% CIs and p-values for the recent-minus-baseline component changes.

    Annual sums within each epoch are treated as the sampling units; the
    difference of period means is tested with Welch's t. The derived variable
    volga_minus_pe tests whether the Volga change exceeds the P-E change while
    respecting the within-year correlation of the two terms.
    """
    from scipy import stats as sstats
    attr = pd.read_csv(ATTR_PATH, parse_dates=["date"]).set_index("date")
    comps = {
        "storage_change": attr["caspian_storage_change_km3"],
        "sea_pe": attr["pe_sea_km3"],
        "river_inflow": attr["estimated_river_inflow_km3"],
        "volga_inflow": attr["inflow_volga_km3_best"],
        "nonvolga_inflow": attr["estimated_nonvolga_inflow_km3"],
        "residual": attr["water_balance_residual_km3"],
        "volga_minus_pe": attr["inflow_volga_km3_best"] - attr["pe_sea_km3"],
    }
    base = ("1993-01-01", "2002-12-01")
    recent = ("2018-01-01", "2025-12-01")
    rows = []
    for cname, s in comps.items():
        def annual(a, b):
            sub = s.loc[a:b]
            ann = sub.groupby(sub.index.year).sum(min_count=12).dropna()
            return ann.to_numpy(float)
        x0, x1 = annual(*base), annual(*recent)
        d = float(x1.mean() - x0.mean())
        se = math.sqrt(x1.var(ddof=1) / len(x1) + x0.var(ddof=1) / len(x0))
        dof = (x1.var(ddof=1) / len(x1) + x0.var(ddof=1) / len(x0)) ** 2 / (
            (x1.var(ddof=1) / len(x1)) ** 2 / (len(x1) - 1)
            + (x0.var(ddof=1) / len(x0)) ** 2 / (len(x0) - 1))
        tcrit = sstats.t.ppf(0.975, dof)
        tstat = d / se
        p = float(2 * sstats.t.sf(abs(tstat), dof))
        rows.append({"component": cname, "n_base": len(x0), "n_recent": len(x1),
                     "base_mean_km3_yr": float(x0.mean()), "recent_mean_km3_yr": float(x1.mean()),
                     "difference_km3_yr": d, "se_km3_yr": se, "welch_dof": dof,
                     "ci95_low": d - tcrit * se, "ci95_high": d + tcrit * se,
                     "t": tstat, "p_value": p})
    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "period_difference_uncertainty.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# 8. GRACE mascon cross-check of the altimetry-hypsometry storage term
# ----------------------------------------------------------------------------

def grace_storage_crosscheck() -> pd.DataFrame | None:
    """Independent (context) validation of the storage term against GRACE/GRACE-FO.

    JPL RL06.3M CRI mascon liquid-water-equivalent thickness is averaged over the
    HydroLAKES Caspian polygon (cos-lat weights) and compared with the
    altimetry+hypsometry storage expressed as equivalent water thickness over the
    median sea area. Both series are anomalies relative to the GRACE 2004-2009
    baseline. GRACE remains a contextual check: its native mascon resolution
    (~3 deg) mixes sea and surrounding-land signal, so amplitude agreement is
    expected to be partial even when phase/trend agree.
    """
    if not GRACE_PATH.exists():
        print("  [skip] GRACE file not present:", GRACE_PATH)
        return None
    import xarray as xr
    import geopandas as gpd
    import shapely
    from scipy import stats as sstats

    ds = xr.open_dataset(GRACE_PATH)
    geoms = gpd.read_file(GPKG_PATH).to_crs(4326).geometry
    poly = geoms.union_all() if hasattr(geoms, "union_all") else geoms.unary_union
    lon = ds["lon"].to_numpy()
    lat = ds["lat"].to_numpy()
    lon2, lat2 = np.meshgrid(np.where(lon > 180, lon - 360, lon), lat)
    mask = shapely.contains_xy(poly, lon2, lat2)
    w = np.cos(np.deg2rad(lat2)) * mask
    lwe = ds["lwe_thickness"]  # cm, anomaly vs 2004.0-2009.999

    def area_mean(da: xr.DataArray) -> pd.Series:
        v = (da * w).sum(dim=("lat", "lon")) / w.sum()
        s = v.to_series()
        s.index = pd.PeriodIndex(s.index, freq="M").to_timestamp()
        return s.groupby(level=0).mean()

    grace = area_mean(lwe).rename("grace_ewt_cm")
    grace_scaled = area_mean(lwe * ds["scale_factor"].fillna(1.0)).rename("grace_scaled_cm")

    hyp = pd.read_csv(HYPS_MONTHLY_PATH, parse_dates=["date"]).set_index("date")
    a_ref = float(hyp["caspian_area_km2"].median())
    ewt_alt = (hyp["caspian_volume_km3"] / a_ref * 1e5).rename("alt_ewt_cm")
    base = slice("2004-01-01", "2009-12-01")
    ewt_alt = ewt_alt - ewt_alt.loc[base].mean()

    both = pd.concat([ewt_alt, grace, grace_scaled], axis=1).dropna(subset=["alt_ewt_cm", "grace_ewt_cm"])

    def trend(s: pd.Series) -> float:
        t = (s.index - s.index[0]).days.to_numpy(float) / 365.25
        return float(np.polyfit(t, s.to_numpy(float), 1)[0])

    r, p = sstats.pearsonr(both["alt_ewt_cm"], both["grace_ewt_cm"])
    def detrend(s: pd.Series) -> pd.Series:
        tt = (s.index - s.index[0]).days.to_numpy(float) / 365.25
        bb, aa = np.polyfit(tt, s.to_numpy(float), 1)
        return s - (aa + bb * tt)
    r_detrended = float(detrend(both["alt_ewt_cm"]).corr(detrend(both["grace_ewt_cm"])))
    r_first_difference = float(both["alt_ewt_cm"].diff().corr(both["grace_ewt_cm"].diff()))
    diff = both["grace_ewt_cm"] - both["alt_ewt_cm"]
    t_alt, t_gr = trend(both["alt_ewt_cm"]), trend(both["grace_ewt_cm"])
    out = pd.DataFrame({
        "metric": ["product", "n_months", "overlap_start", "overlap_end",
                   "pearson_r_raw", "p_value_raw", "pearson_r_detrended",
                   "pearson_r_first_difference", "grace_trend_cm_per_year",
                   "altimetry_storage_trend_cm_per_year", "trend_ratio_grace_over_alt",
                   "sd_of_difference_cm", "grace_trend_km3_per_year_over_median_area",
                   "pearson_r_with_scale_factor", "grace_scaled_trend_cm_per_year"],
        "value": ["JPL GRACE/GRACE-FO RL06.3M v04 CRI mascon", len(both),
                  str(both.index.min().date()), str(both.index.max().date()),
                  round(float(r), 4), float(p), round(r_detrended, 4),
                  round(r_first_difference, 4), round(t_gr, 3), round(t_alt, 3),
                  round(t_gr / t_alt, 3), round(float(diff.std(ddof=1)), 2),
                  round(t_gr * a_ref * 1e-5, 2),
                  round(float(both["alt_ewt_cm"].corr(both["grace_scaled_cm"])), 4),
                  round(trend(both["grace_scaled_cm"].dropna()), 3)],
    })
    out.to_csv(MDIR / "grace_storage_crosscheck.csv", index=False)
    both.to_csv(MDIR / "grace_vs_altimetry_storage_monthly.csv")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.plot(both.index, both["alt_ewt_cm"], lw=1.2, label="Altimetry + GEBCO hypsometry (this study)")
        ax.plot(both.index, both["grace_ewt_cm"], lw=1.0, alpha=0.9,
                label="GRACE/GRACE-FO JPL mascon (CRI)")
        ax.set_ylabel("Caspian storage anomaly (cm EWT)")
        ax.legend(fontsize=9)
        ax.set_title(f"Storage cross-check: detrended r={r_detrended:.3f}, trends {t_alt:.1f} vs {t_gr:.1f} cm/yr "
                     f"(ratio {t_gr/t_alt:.2f})", fontsize=10)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(MDIR / "grace_vs_altimetry_storage.png", dpi=130)
        plt.close(fig)
    except Exception as exc:
        print("  [warn] figure skipped:", exc)
    return out


# ----------------------------------------------------------------------------
# 9. Review round 3: homogeneous-series attribution with bootstrap uncertainty
# ----------------------------------------------------------------------------

def _welch(x0: np.ndarray, x1: np.ndarray) -> dict:
    from scipy import stats as sstats
    d = float(x1.mean() - x0.mean())
    v = x1.var(ddof=1) / len(x1) + x0.var(ddof=1) / len(x0)
    dof = v ** 2 / ((x1.var(ddof=1) / len(x1)) ** 2 / (len(x1) - 1)
                    + (x0.var(ddof=1) / len(x0)) ** 2 / (len(x0) - 1))
    se = math.sqrt(v)
    p = float(2 * sstats.t.sf(abs(d / se), dof))
    return dict(diff=d, se=se, dof=dof, p=p)


def _annual(s: pd.Series, a: str, b: str) -> np.ndarray:
    sub = s.loc[a:b]
    ann = sub.groupby(sub.index.year).sum(min_count=12).dropna()
    return ann.to_numpy(float)


def homogeneous_epoch_changes() -> pd.DataFrame:
    """Recent-vs-baseline changes measured on homogeneous series (calibrated
    proxy applied continuously), so that no series switches measurement system
    inside the comparison. The mixed-source composite values are retained as a
    sensitivity, with the difference attributed to the observation-proxy offset.
    """
    master = pd.read_csv(MASTER_PATH, parse_dates=["date"]).set_index("date")
    attr = pd.read_csv(ATTR_PATH, parse_dates=["date"]).set_index("date")
    base, recent = ("1993-01-01", "2002-12-01"), ("2018-01-01", "2025-12-01")

    volga_h = master["inflow_volga_km3_calibrated_proxy"]
    nonvolga_cols = [f"inflow_{b}_km3_calibrated_proxy"
                     for b in ("kura_aras", "ural", "terek", "sulak", "sefirdroor")]
    nonvolga_h = master[nonvolga_cols].sum(axis=1, min_count=5) \
        + master["inflow_atrek_km3_best"] + master["inflow_emba_km3_best"]
    series = {
        "volga_homogeneous": volga_h,
        "nonvolga_homogeneous": nonvolga_h,
        "river_homogeneous": volga_h + nonvolga_h,
        "volga_composite": attr["inflow_volga_km3_best"],
        "nonvolga_composite": attr["estimated_nonvolga_inflow_km3"],
        "river_composite": attr["estimated_river_inflow_km3"],
        "volga_minus_pe_homogeneous": volga_h - attr["pe_sea_km3"],
    }
    rows = []
    for name, s in series.items():
        x0, x1 = _annual(s, *base), _annual(s, *recent)
        w = _welch(x0, x1)
        from scipy import stats as sstats
        tcrit = sstats.t.ppf(0.975, w["dof"])
        rows.append({"series": name, "n_base": len(x0), "n_recent": len(x1),
                     "base_mean_km3_yr": float(x0.mean()), "recent_mean_km3_yr": float(x1.mean()),
                     "difference_km3_yr": w["diff"], "welch_se": w["se"],
                     "ci95_low": w["diff"] - tcrit * w["se"],
                     "ci95_high": w["diff"] + tcrit * w["se"], "p_welch": w["p"]})
    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "homogeneous_epoch_changes.csv", index=False)
    return df


def volga_bootstrap_ci(n_boot: int = 2000, block: int = 24, seed: int = 42,
                       output_path: Path | None = None) -> pd.DataFrame:
    """Moving-block bootstrap uncertainty for the homogeneous Volga change.

    Sources combined: (i) interannual sampling variability of the annual proxy
    series (Welch); (ii) calibration-coefficient uncertainty, from refitting the
    OLS calibration on block-resampled overlap pairs; (iii) calibration-residual
    epoch-mean uncertainty, from block-resampled in-sample residuals. ERA5-Land
    structural (forcing) error is not quantifiable here and is stated as a
    limitation.
    """
    rng = np.random.default_rng(seed)
    master = pd.read_csv(MASTER_PATH, parse_dates=["date"]).set_index("date")
    obs_col, proxy_col = CALIB_PAIRS["volga"]
    pair = master[[obs_col, proxy_col]].dropna()
    x = pair[proxy_col].to_numpy(float)
    y = pair[obs_col].to_numpy(float)
    n = len(pair)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - np.clip(intercept + slope * x, 0, None)

    q = master[proxy_col]
    base, recent = ("1993-01-01", "2002-12-01"), ("2018-01-01", "2025-12-01")

    def epoch_annual_mean(a, b, s_, i_):
        sub = q.loc[a:b]
        cal = np.clip(i_ + s_ * sub, 0, None)
        ann = cal.groupby(cal.index.year).sum(min_count=12).dropna()
        return float(ann.mean())

    d_point = epoch_annual_mean(*recent, slope, intercept) - epoch_annual_mean(*base, slope, intercept)

    nblocks = math.ceil(n / block)
    valid_starts = calendar_block_starts(pair.index, block)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.choice(valid_starts, size=nblocks)
        idx = np.concatenate([np.arange(s0, s0 + block) for s0 in starts])[:n]
        s_i, i_i = np.polyfit(x[idx], y[idx], 1)
        d_cal = epoch_annual_mean(*recent, s_i, i_i) - epoch_annual_mean(*base, s_i, i_i)
        # residual epoch-mean term: independent block means for each epoch (annualized)
        def eps_annual(months):
            k = math.ceil(months / block)
            st = rng.choice(valid_starts, size=k)
            ridx = np.concatenate([np.arange(s0, s0 + block) for s0 in st])[:months]
            return float(resid[ridx].mean()) * 12.0
        deltas[i] = d_cal + (eps_annual(96) - eps_annual(120))
    se_boot = float(deltas.std(ddof=1))

    # Calibration-window sensitivity diagnoses non-stationarity; it is not folded
    # into the conditional bootstrap CI because it cannot quantify post-overlap
    # ERA5-Land structural error.
    k_half = n // 2
    d_windows = []
    for ii in (np.arange(0, k_half), np.arange(k_half, n)):
        s_i, i_i = np.polyfit(x[ii], y[ii], 1)
        d_windows.append(epoch_annual_mean(*recent, s_i, i_i)
                         - epoch_annual_mean(*base, s_i, i_i))

    vh = master["inflow_volga_km3_calibrated_proxy"]
    w = _welch(_annual(vh, *base), _annual(vh, *recent))
    se_tot = math.sqrt(w["se"] ** 2 + se_boot ** 2)
    from scipy import stats as sstats
    p_tot = float(2 * sstats.norm.sf(abs(d_point / se_tot)))
    out = pd.DataFrame({"metric": [
        "delta_point_km3_yr", "welch_interannual_se", "bootstrap_calibration_se",
        "combined_se", "ci95_low", "ci95_high", "p_value_combined",
        "n_boot", "block_months", "bootstrap_ci95_low_calib_only", "bootstrap_ci95_high_calib_only",
        "delta_first_half_calibration", "delta_second_half_calibration",
        "valid_calendar_block_starts", "excluded_gap_crossing_starts",
        "interval_scope"],
        "value": [round(d_point, 2), round(w["se"], 2), round(se_boot, 2),
                  round(se_tot, 2), round(d_point - 1.96 * se_tot, 2),
                  round(d_point + 1.96 * se_tot, 2), p_tot, n_boot, block,
                  round(float(np.percentile(deltas, 2.5)), 2),
                  round(float(np.percentile(deltas, 97.5)), 2),
                  round(float(d_windows[0]), 2), round(float(d_windows[1]), 2),
                  len(valid_starts), n - block + 1 - len(valid_starts),
                  "conditional on stationary clipped-linear ERA5-Land calibration; excludes forcing/model structural error"]})
    out.to_csv(output_path if output_path is not None else MDIR / "volga_change_bootstrap_ci.csv", index=False)
    return out


def calibration_anomaly_validation(output_path: Path | None = None) -> pd.DataFrame:
    """Validation of the Volga calibration on the scales that matter for epoch
    attribution: deseasonalized monthly anomalies, annual sums, multiyear trend
    fidelity, and split-sample parameter stability; plus a routing-lag test on
    deseasonalized anomalies (the raw-series lag test is dominated by the shared
    seasonal cycle).
    """
    master = pd.read_csv(MASTER_PATH, parse_dates=["date"]).set_index("date")
    rows = []
    for basin, (obs_col, proxy_col) in CALIB_PAIRS.items():
        pair = master[[obs_col, proxy_col]].dropna()
        if len(pair) < 60:
            continue
        x = pair[proxy_col].to_numpy(float)
        y = pair[obs_col].to_numpy(float)
        slope, intercept = np.polyfit(x, y, 1)
        pred = pd.Series(np.clip(intercept + slope * x, 0, None), index=pair.index)
        obs = pair[obs_col]

        def desea(s: pd.Series) -> pd.Series:
            return s - s.groupby(s.index.month).transform("mean")

        oa, pa = desea(obs), desea(pred)
        m_anom = metrics(oa.to_numpy(), pa.to_numpy())
        ann_o = obs.groupby(obs.index.year).sum(min_count=12).dropna()
        ann_p = pred.groupby(pred.index.year).sum(min_count=12).reindex(ann_o.index)
        m_ann = metrics(ann_o.to_numpy(), ann_p.to_numpy())
        yrs = ann_o.index.to_numpy(float)
        tr_o = float(np.polyfit(yrs, ann_o.to_numpy(), 1)[0])
        tr_p = float(np.polyfit(yrs, ann_p.to_numpy(), 1)[0])
        # split-sample slope stability
        k = len(pair) // 2
        s1 = np.polyfit(x[:k], y[:k], 1)[0]
        s2 = np.polyfit(x[k:], y[k:], 1)[0]
        # lag test on deseasonalized anomalies
        best_lag, best_r = 0, -np.inf
        xa = desea(pair[proxy_col])
        for lag in range(0, 4):
            r = float(oa.corr(calendar_lag(xa, lag)))
            if np.isfinite(r) and r > best_r:
                best_lag, best_r = lag, r
        rows.append({"basin": basin, "n": len(pair),
                     "anom_r": round(m_anom["r"], 3), "anom_nse": round(m_anom["nse"], 3),
                     "annual_r": round(m_ann["r"], 3), "annual_nse": round(m_ann["nse"], 3),
                     "annual_trend_obs_km3_yr_per_yr": round(tr_o, 3),
                     "annual_trend_pred_km3_yr_per_yr": round(tr_p, 3),
                     "beta_first_half": round(float(s1), 3), "beta_second_half": round(float(s2), 3),
                     "beta_ratio": round(float(s2 / s1), 3) if s1 else np.nan,
                     "anom_best_lag": best_lag, "anom_best_lag_r": round(best_r, 3)})
    df = pd.DataFrame(rows)
    df.to_csv(output_path if output_path is not None else MDIR / "calibration_anomaly_validation.csv", index=False)
    return df


def acceleration_test() -> pd.DataFrame:
    """Formal slope-difference test: continuous piecewise-linear (segmented)
    regression on monthly level restricted exactly to 1993-01 through 2025-12,
    with prespecified knots at the epoch boundaries and HAC(24) errors; reports
    each segment slope and the recent-minus-baseline
    slope difference with CI and p-value.
    """
    import statsmodels.api as sm
    attr = pd.read_csv(ATTR_PATH, parse_dates=["date"]).set_index("date")
    lvl = attr.loc["1993-01-01":"2025-12-01", "caspian_level_cm"].dropna()
    t = (lvl.index - lvl.index[0]).days.to_numpy(float) / 365.25
    knots = [(pd.Timestamp(f"{y}-01-01") - lvl.index[0]).days / 365.25 for y in (2003, 2011, 2018)]
    X = np.column_stack([t] + [np.maximum(0.0, t - k) for k in knots])
    res = sm.OLS(lvl.to_numpy(float), sm.add_constant(X)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 24})
    b = res.params
    V = res.cov_params()
    seg_slopes = [b[1], b[1] + b[2], b[1] + b[2] + b[3], b[1] + b[2] + b[3] + b[4]]
    # recent slope - baseline slope = b2 + b3 + b4
    c = np.zeros(len(b)); c[2:5] = 1.0
    d = float(c @ b)
    se = float(np.sqrt(c @ V @ c))
    from scipy import stats as sstats
    p = float(2 * sstats.norm.sf(abs(d / se)))
    out = pd.DataFrame({"metric": [
        "slope_1993_2002", "slope_2003_2010", "slope_2011_2017", "slope_2018_2025",
        "slope_diff_recent_minus_baseline", "se_hac", "ci95_low", "ci95_high", "p_value",
        "hac_maxlags", "analysis_start", "analysis_end"],
        "value": [round(float(s), 3) for s in seg_slopes]
                 + [round(d, 3), round(se, 3), round(d - 1.96 * se, 3), round(d + 1.96 * se, 3), p,
                    24, "1993-01", "2025-12"]})
    out.to_csv(MDIR / "acceleration_slope_difference.csv", index=False)
    return out


def hypsometry_sensitivity() -> pd.DataFrame:
    """Sensitivity of epoch storage change to (a) a vertical datum offset between
    the DAHITI (EGM2008) levels and the GEBCO elevations, and (b) the
    integer-metre quantization of GEBCO (stepped vs smoothed area curve).
    """
    cur = pd.read_csv(CURVE_PATH)
    attr = pd.read_csv(ATTR_PATH, parse_dates=["date"]).set_index("date")
    hyp = pd.read_csv(HYPS_MONTHLY_PATH, parse_dates=["date"]).set_index("date")
    lvl_m = (hyp["caspian_level_used_m"] if "caspian_level_used_m" in hyp.columns
             else attr["caspian_level_cm"].interpolate(limit=1) / 100.0).dropna()

    lv = cur["level_m"].to_numpy()
    vol = cur["volume_km3"].to_numpy()
    area = cur["area_km2"].to_numpy()
    # smoothed area: linear between integer-band centers; reintegrated volume
    band = np.floor(lv).astype(int)
    centers, a_band = [], []
    for bnd in np.unique(band):
        m_ = band == bnd
        centers.append(bnd + 0.5)
        a_band.append(area[m_].mean())
    a_smooth = np.interp(lv, centers, a_band)
    v_smooth = vol[0] + np.concatenate([[0.0], np.cumsum(0.5 * (a_smooth[1:] + a_smooth[:-1]) * np.diff(lv) * 1e-3)])

    def epoch_ds(v_curve: np.ndarray, offset_m: float = 0.0) -> dict:
        v = pd.Series(np.interp(lvl_m.to_numpy() + offset_m, lv, v_curve), index=lvl_m.index)
        ds = v.diff()
        out = {}
        for label, y0, y1 in PERIODS:
            sub = ds.loc[f"{y0}-01-01":f"{y1}-12-01"]
            out[label] = float(sub.sum() / (len(sub) / 12.0))
        return out

    ref = epoch_ds(vol)
    rows = []
    for name, v_curve, off in [("reference_stepped", vol, 0.0),
                               ("smoothed_area_curve", v_smooth, 0.0),
                               ("datum_offset_+0.5m", vol, +0.5),
                               ("datum_offset_-0.5m", vol, -0.5),
                               ("datum_offset_+1.0m", vol, +1.0),
                               ("datum_offset_-1.0m", vol, -1.0)]:
        e = epoch_ds(v_curve, off)
        rows.append({"case": name, **{f"dS_{k}": round(v, 2) for k, v in e.items()},
                     "max_abs_diff_vs_reference": round(max(abs(e[k] - ref[k]) for k in ref), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(MDIR / "hypsometry_sensitivity.csv", index=False)
    return df


def pe_mask_composition() -> pd.DataFrame | None:
    """Sensitivity of over-sea P-E to shoreline-mask composition: the ERA5 P and E
    rates are averaged over the static HydroLAKES mask, but part of that area has
    dried as the level fell. Compare epoch-mean P-E rates averaged over the full
    mask versus over the always-wet interior (GEBCO bed below the final level),
    and translate the difference into km3/yr on the recent epoch. Coastal ERA5
    cells receive fractional wet-area weights derived from native GEBCO pixels.
    """
    grid_path = ROOT / "data" / "era5-caspian-sea" / "data_stream-moda_stepType-avgad.nc"
    if not grid_path.exists():
        print("  [skip] gridded ERA5 not present")
        return None
    import xarray as xr
    import geopandas as gpd
    import shapely
    ds = xr.open_dataset(grid_path)
    tp = ds["tp"] * 100.0 * ds.valid_time.dt.days_in_month  # m/day -> cm/month
    ev = ds["e"] * 100.0 * ds.valid_time.dt.days_in_month
    geoms = gpd.read_file(GPKG_PATH).to_crs(4326).geometry
    poly = geoms.union_all() if hasattr(geoms, "union_all") else geoms.unary_union
    lon2, lat2 = np.meshgrid(ds.longitude.to_numpy(), ds.latitude.to_numpy())
    in_poly = shapely.contains_xy(poly, lon2, lat2)

    hyp = pd.read_csv(HYPS_MONTHLY_PATH, parse_dates=["date"]).set_index("date")
    lvl_col = "caspian_level_used_m" if "caspian_level_used_m" in hyp.columns else "caspian_level_m"
    lvl_m = hyp[lvl_col].dropna()

    geb = xr.open_dataset(ROOT / "data" / "bathymetry" / "gebco_caspian_2026.nc")
    dlat = float(abs(ds.latitude[1] - ds.latitude[0]))
    dlon = float(abs(ds.longitude[1] - ds.longitude[0]))
    final_level = float(lvl_m.iloc[-1])
    frac_deep = np.zeros_like(lon2)
    for i, la in enumerate(ds.latitude.to_numpy()):
        sel = geb.elevation.sel(lat=slice(la - dlat / 2, la + dlat / 2))
        for j, lo in enumerate(ds.longitude.to_numpy()):
            cell = sel.sel(lon=slice(lo - dlon / 2, lo + dlon / 2))
            if cell.size:
                frac_deep[i, j] = float((cell <= final_level).mean())
    w = np.cos(np.deg2rad(lat2))
    m_full = w * in_poly
    m_deep = w * in_poly * frac_deep

    def rate(mask2d) -> pd.Series:
        pe = (tp + ev)
        v = (pe * xr.DataArray(mask2d, dims=("latitude", "longitude"))).sum(("latitude", "longitude")) / mask2d.sum()
        s = v.to_series()
        s.index = pd.PeriodIndex(s.index, freq="M").to_timestamp()
        return s

    r_full, r_deep = rate(m_full), rate(m_deep)
    a_ref = 376864.0
    rows = []
    for label, y0, y1 in (("1993-2002", 1993, 2002), ("2018-2025", 2018, 2025)):
        f = r_full.loc[f"{y0}-01-01":f"{y1}-12-01"]
        d = r_deep.loc[f"{y0}-01-01":f"{y1}-12-01"]
        rows.append({"period": label,
                     "pe_rate_full_mask_cm_mo": round(float(f.mean()), 3),
                     "pe_rate_deep_mask_cm_mo": round(float(d.mean()), 3),
                     "rate_diff_cm_mo": round(float(f.mean() - d.mean()), 3),
                     "km3_yr_equiv_at_median_area": round(float(f.mean() - d.mean()) * a_ref * 1e-5 * 12, 2)})
    delta_full = rows[1]["pe_rate_full_mask_cm_mo"] - rows[0]["pe_rate_full_mask_cm_mo"]
    delta_deep = rows[1]["pe_rate_deep_mask_cm_mo"] - rows[0]["pe_rate_deep_mask_cm_mo"]
    rows.append({"period": "epoch_change_composition_effect",
                 "pe_rate_full_mask_cm_mo": round(delta_full, 3),
                 "pe_rate_deep_mask_cm_mo": round(delta_deep, 3),
                 "rate_diff_cm_mo": round(delta_full - delta_deep, 3),
                 "km3_yr_equiv_at_median_area": round((delta_full - delta_deep) * a_ref * 1e-5 * 12, 2)})
    df = pd.DataFrame(rows)
    df["final_level_threshold_m"] = round(final_level, 3)
    df.to_csv(MDIR / "pe_mask_composition_sensitivity.csv", index=False)
    return df


def pe_independent_reanalysis() -> pd.DataFrame | None:
    """Compare both products on the SAME dynamic/fixed area and complete epochs.

    The polygon average includes native NCEP land cells. A water-cell-only
    sensitivity is exported separately; neither case is independent gauging.
    """
    ncep_dir = ROOT / "data" / "ncep"
    if not all((ncep_dir / name).exists() for name in
               ("prate.sfc.mon.mean.nc", "lhtfl.sfc.mon.mean.nc", "land.sfc.gauss.nc")):
        print("  [skip] NCEP files not present")
        return None
    from caspian_review_checks import ncep_polygon_monthly, pe_comparison
    ncep, cells, meta = ncep_polygon_monthly(ROOT)
    master = pd.read_csv(MASTER_PATH, parse_dates=["date"]).set_index("date")
    monthly, comparison = pe_comparison(master, ncep)
    monthly.to_csv(MDIR / "pe_paired_monthly.csv", index_label="date")
    cells.to_csv(MDIR / "pe_ncep_native_cell_support.csv", index=False)
    comparison.to_csv(MDIR / "pe_matched_area_comparison.csv", index=False)
    def change(series, basis):
        return float(comparison.loc[(comparison.series == series) &
                                    (comparison.area_basis == basis), "change_km3_year"].iloc[0])
    values = {"product": "NCEP/NCAR R1, fractional polygon (includes native land cells)",
              "cells_with_polygon_overlap": meta["n_overlap_cells"],
              "native_land_overlap_fraction": meta["native_land_overlap_fraction"],
              "comparison_months": len(monthly),
              "epoch_change_km3_yr_dynamic_area": change("polygon_pe_cm", "dynamic_area"),
              "epoch_change_km3_yr_at_median_area": change("polygon_pe_cm", "fixed_area"),
              "era5_epoch_change_km3_yr": change("era5_pe_cm", "dynamic_area"),
              "era5_epoch_change_km3_yr_at_median_area": change("era5_pe_cm", "fixed_area"),
              "native_water_sensitivity_change_km3_yr_dynamic_area": change("native_water_pe_cm", "dynamic_area")}
    out = pd.DataFrame({"metric": list(values), "value": list(values.values())})
    out.to_csv(MDIR / "pe_independent_ncep.csv", index=False)
    return out


def write_summary() -> None:
    """Regenerate METHODOLOGY_ENHANCEMENTS_SUMMARY.md from the CSVs actually on
    disk, so the summary can never go stale relative to the tables."""
    import datetime
    parts = [
        "# Methodology enhancement results (auto-generated)",
        "",
        f"Regenerated {datetime.date.today().isoformat()} by `methodology_enhancements.py` "
        "(env `ds`) directly from the CSVs in `output/methodology/`. "
        "Do not edit by hand — rerun the script.",
    ]
    for path in sorted(MDIR.glob("*.csv")):
        df = pd.read_csv(path)
        if len(df) > 60:
            continue
        parts.append(f"\n## {path.name}\n")
        parts.append(df.round(4).to_markdown(index=False))
    (MDIR / "METHODOLOGY_ENHANCEMENTS_SUMMARY.md").write_text("\n".join(parts) + "\n")
    print(f"  summary regenerated from {len(list(MDIR.glob('*.csv')))} CSVs")


def main() -> None:
    print("[1] altimetry uncertainty")
    alt, sem_cm = altimetry_uncertainty()
    print(alt.to_string(index=False))
    print("\n[1b] altimetry two-product cross-validation (DAHITI vs G-REALM)")
    xval = altimetry_cross_validation()
    if xval is not None:
        print(xval.to_string(index=False))
    print("\n[1d] altimetry third-product cross-validation (DAHITI vs Hydroweb/C3S)")
    hwc = altimetry_hydroweb_comparison()
    if hwc is not None:
        print(hwc.to_string(index=False))
    print("\n[1c] external trend comparison (our trend over published windows)")
    print(external_trend_comparison().to_string(index=False))
    print("\n[2] change-point epoch validation")
    print(changepoint_epochs().to_string(index=False))
    print("\n[2b] cross-series change-point analysis")
    ccs = changepoint_cross_series()
    print(ccs[ccs["method"].isin(["piecewise-linear, BIC-selected", "Pettitt mean-shift"])]
          .to_string(index=False))
    print("\n[2c] Volga splice-artifact validation")
    print(volga_splice_validation().to_string(index=False))
    print("\n[3] calibration metrics")
    cal, ho = calibration_metrics()
    print(fmt(cal).to_string(index=False))
    print("-- hold-out --")
    print(fmt(ho).to_string(index=False))
    print("\n[3b] calibration lag test")
    print(fmt(calibration_lag_test()).to_string(index=False))
    print("\n[4] hypsometry validation")
    hv, gebco_area_med = hypsometry_validation()
    print(fmt(hv).to_string(index=False))
    print("\n[5] level trend confidence intervals")
    print(fmt(trend_confidence()).to_string(index=False))
    print("\n[6] component + residual uncertainty propagation")
    print(fmt(uncertainty_propagation(cal, sem_cm, gebco_area_med)).to_string(index=False))
    print("\n[7] period-mean CIs")
    print(fmt(period_mean_cis()).to_string(index=False))
    print("\n[7b] period-difference uncertainty (recent vs baseline, Welch)")
    print(fmt(period_difference_uncertainty()).to_string(index=False))
    print("\n[8] GRACE storage cross-check")
    gcc = grace_storage_crosscheck()
    if gcc is not None:
        print(gcc.to_string(index=False))
    print("\n[9a] homogeneous-series epoch changes")
    print(fmt(homogeneous_epoch_changes()).to_string(index=False))
    print("\n[9b] Volga change bootstrap CI")
    print(volga_bootstrap_ci().to_string(index=False))
    print("\n[9c] calibration anomaly/trend validation")
    print(calibration_anomaly_validation().to_string(index=False))
    print("\n[9d] acceleration slope-difference test")
    print(acceleration_test().to_string(index=False))
    print("\n[9e] hypsometry sensitivity (datum, quantization)")
    print(hypsometry_sensitivity().to_string(index=False))
    print("\n[9f] P-E mask-composition sensitivity")
    pmc = pe_mask_composition()
    if pmc is not None:
        print(pmc.to_string(index=False))
    print("\n[9g] independent P-E reanalysis check (NCEP/NCAR R1)")
    pin = pe_independent_reanalysis()
    if pin is not None:
        print(pin.to_string(index=False))
    print("\n[10] regenerate summary")
    write_summary()
    print(f"\nAll tables written to {MDIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

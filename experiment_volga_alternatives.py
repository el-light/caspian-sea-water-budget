#!/usr/bin/env python3
"""Isolated, retrospective Volga calibration experiment. No core-file writes.

See docs/volga_alternative_methodology/PROTOCOL.md. Post-2010 observations never
enter fitting or selection. Outputs are annual sensitivities, not a replacement
monthly water-balance dataset or a claim of complete physical validation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/volga_alternative_methodology"
OUT = ROOT / "output/volga_alternative_methodology"
OBS = "volga_discharge_km3_month"
RAW = "runoff_volga_km3_proxy"
ORIGINAL = "inflow_volga_km3_calibrated_proxy"
METHODS = ("monthly_ols", "annual_ols", "annual_recent15",
           "monthly_anomaly", "annual_climatology")
LABELS = {
    "monthly_ols": "Original monthly fit",
    "annual_ols": "Annual fit (all history)",
    "annual_recent15": "Annual fit (last 15 years)",
    "monthly_anomaly": "Seasonally adjusted monthly fit",
    "annual_climatology": "Historical annual mean",
}
FOLDS = ((1989, 1990, 1994), (1994, 1995, 1999), (1999, 2000, 2004))
EPOCHS = ((1993, 2002), (2003, 2010), (2011, 2017), (2018, 2025))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_frozen(root: Path = ROOT) -> dict:
    manifest = json.loads((root / "docs/volga_alternative_methodology/frozen_inputs.json").read_text())
    for name, expected in manifest.items():
        if sha256(root / name) != expected:
            raise ValueError(f"Frozen input changed: {name}; investigate, do not refresh silently")
    # Also protect all sources in the previous validation manifest.
    earlier = json.loads((root / "docs/volga_validation/frozen_inputs.json").read_text())
    for name, expected in earlier["sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Earlier validation input changed: {name}")
    return manifest


def validate_months(index: pd.Index) -> None:
    if not isinstance(index, pd.DatetimeIndex) or index.hasnans:
        raise ValueError("Valid DatetimeIndex required")
    if not index.is_monotonic_increasing or index.to_period("M").duplicated().any():
        raise ValueError("Require sorted, unique calendar months")


def annual_sum(series: pd.Series, nonnegative: bool = True) -> pd.Series:
    validate_months(series.index)
    values = series.to_numpy(float)
    if np.isinf(values).any() or (nonnegative and (values[np.isfinite(values)] < 0).any()):
        raise ValueError("Invalid monthly volume")
    result = series.groupby(series.index.year).sum(min_count=12)
    result.index.name = "year"
    return result


def linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or len(x) != len(y) or not np.isfinite(np.r_[x, y]).all():
        raise ValueError("Need finite paired training values")
    xc = x - x.mean()
    denom = float(xc @ xc)
    if denom <= np.finfo(float).eps:
        raise ValueError("Constant training predictor")
    beta = float(xc @ (y - y.mean()) / denom)
    return beta, float(y.mean() - beta * x.mean())


@dataclass
class Fitted:
    method: str
    cutoff: int
    first_year: int
    last_year: int
    train_years: list[int]
    n_months: int
    slope: float
    intercept: float
    month_intercepts: dict[int, float]
    runoff_annual_min: float
    runoff_annual_max: float


def fit_method(monthly: pd.DataFrame, method: str, cutoff: int) -> Fitted:
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if cutoff > 2010:
        raise ValueError("No post-2010 training allowed")
    validate_months(monthly.index)
    train = monthly.loc[monthly.index.year <= cutoff, [OBS, RAW]].copy()
    if method == "annual_recent15":
        train = train.loc[train.index.year >= cutoff - 14]
    ann = pd.concat([annual_sum(train[OBS]), annual_sum(train[RAW])], axis=1).dropna()
    if len(ann) < 8:
        raise ValueError("At least eight complete training years required")
    # Equal annual coverage across methods: do not fit partly observed years.
    train = train.loc[train.index.year.isin(ann.index)].dropna()
    month_intercepts = {}
    if method == "monthly_ols":
        slope, intercept = linear_fit(train[RAW].to_numpy(), train[OBS].to_numpy())
    elif method in {"annual_ols", "annual_recent15"}:
        slope, intercept = linear_fit(ann[RAW].to_numpy(), ann[OBS].to_numpy())
    elif method == "monthly_anomaly":
        means = train.groupby(train.index.month)[[OBS, RAW]].mean()
        if len(means) != 12:
            raise ValueError("All calendar months required")
        centered = train - train.groupby(train.index.month).transform("mean")
        slope, _ = linear_fit(centered[RAW].to_numpy(), centered[OBS].to_numpy())
        month_intercepts = {int(k): float(row[OBS] - slope * row[RAW])
                            for k, row in means.iterrows()}
        intercept = 0.0  # Month-specific values above replace a common intercept.
    else:
        slope, intercept = 0.0, float(ann[OBS].mean())
    return Fitted(method, cutoff, int(ann.index.min()), int(ann.index.max()),
                  list(map(int, ann.index)), len(train), slope, intercept,
                  month_intercepts, float(ann[RAW].min()), float(ann[RAW].max()))


def predict_annual(model: Fitted, monthly: pd.DataFrame) -> pd.DataFrame:
    raw = annual_sum(monthly[RAW])
    if model.method in {"monthly_ols", "monthly_anomaly"}:
        if model.method == "monthly_anomaly":
            intercept = pd.Series([model.month_intercepts[int(m)] for m in monthly.index.month],
                                  index=monthly.index)
        else:
            intercept = model.intercept
        unclip = intercept + model.slope * monthly[RAW]
        pred = annual_sum(unclip.clip(lower=0))
        clipped = (unclip < 0).groupby(unclip.index.year).sum()
    else:
        unclip = model.intercept + model.slope * raw
        pred = unclip.clip(lower=0)
        clipped = (unclip < 0).astype(int)
    frame = pd.DataFrame({"prediction_km3_year": pred, "runoff_km3_year": raw,
                          "n_clipped_values": clipped})
    # Monthly-derived clipping counts have an unnamed year index. Joining them
    # must not erase the year key used by exported diagnostics.
    frame.index.name = "year"
    frame["complete_year"] = raw.notna()
    frame.loc[~frame.complete_year, "n_clipped_values"] = np.nan
    frame["outside_training_annual_runoff_range"] = (
        (raw < model.runoff_annual_min) | (raw > model.runoff_annual_max))
    return frame


def paired_metrics(years, observed, predicted) -> dict:
    years = np.asarray(years, int)
    obs, pred = np.asarray(observed, float), np.asarray(predicted, float)
    if len(obs) < 3 or len(obs) != len(pred) or len(years) != len(obs):
        raise ValueError("Require at least three matched annual pairs")
    if len(np.unique(years)) != len(years) or not np.isfinite(np.r_[obs, pred]).all():
        raise ValueError("Require finite values and unique years")
    err = pred - obs
    variance = float(np.sum((obs - obs.mean()) ** 2))
    correlation = float(np.corrcoef(obs, pred)[0, 1]) if obs.std() > 1e-12 and pred.std() > 1e-12 else np.nan
    return {"n_years": len(obs), "first_year": int(years.min()), "last_year": int(years.max()),
            "observed_mean_km3_year": float(obs.mean()), "predicted_mean_km3_year": float(pred.mean()),
            "bias_km3_year": float(err.mean()), "rmse_km3_year": float(np.sqrt(np.mean(err ** 2))),
            "centered_rmse_km3_year": float(np.sqrt(np.mean((err - err.mean()) ** 2))),
            "predicted_observed_std_ratio": float(pred.std() / obs.std()) if obs.std() > 0 else np.nan,
            "mae_km3_year": float(np.mean(np.abs(err))), "pearson_r": correlation,
            "nse": float(1 - np.sum(err ** 2) / variance) if variance > 0 else np.nan,
            "observed_trend_km3_year_per_year": float(stats.linregress(years, obs).slope),
            "predicted_trend_km3_year_per_year": float(stats.linregress(years, pred).slope),
            "trend_difference_km3_year_per_year": float(stats.linregress(years, err).slope)}


def evaluate_window(monthly: pd.DataFrame, cutoff: int, start: int, end: int):
    if not cutoff < start <= end <= 2010:
        raise ValueError("Training must precede a pre-2011 test window")
    observed = annual_sum(monthly[OBS]).loc[start:end].dropna()
    metrics_rows, records, models = [], [], []
    for method in METHODS:
        model = fit_method(monthly, method, cutoff)
        prediction = predict_annual(model, monthly).prediction_km3_year.reindex(observed.index)
        rec = {"method": method, "train_cutoff": cutoff, "test_start": start, "test_end": end,
               "n_training_years": len(model.train_years),
               **paired_metrics(observed.index, observed, prediction)}
        metrics_rows.append(rec)
        for year in observed.index:
            records.append({"method": method, "train_cutoff": cutoff, "year": int(year),
                            "observed_km3_year": float(observed.loc[year]),
                            "predicted_km3_year": float(prediction.loc[year])})
        models.append(asdict(model))
    return pd.DataFrame(metrics_rows), pd.DataFrame(records), models


def select_development(monthly: pd.DataFrame):
    all_metrics, all_predictions, fits = [], [], []
    for cutoff, start, end in FOLDS:
        met, pred, models = evaluate_window(monthly, cutoff, start, end)
        all_metrics.append(met)
        all_predictions.append(pred)
        fits.extend(models)
    predictions = pd.concat(all_predictions, ignore_index=True)
    scores = []
    for method in METHODS:
        p = predictions.loc[predictions.method == method].sort_values("year")
        scores.append({"method": method, **paired_metrics(p.year, p.observed_km3_year, p.predicted_km3_year)})
    scores = pd.DataFrame(scores).sort_values("rmse_km3_year", kind="stable").reset_index(drop=True)
    return str(scores.iloc[0].method), scores, pd.concat(all_metrics, ignore_index=True), predictions, fits


def complete_mean(series: pd.Series, start: int, end: int) -> float:
    selected = series.reindex(range(start, end + 1))
    if selected.isna().any():
        raise ValueError(f"Incomplete epoch {start}-{end}")
    return float(selected.mean())


def epoch_contrasts(annual: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        base = complete_mean(annual[method], 1993, 2002)
        recent = complete_mean(annual[method], 2018, 2025)
        common = complete_mean(annual[method], 2011, 2020)
        rows.append({"method": method, "baseline_1993_2002_km3_year": base,
                     "recent_2018_2025_km3_year": recent, "delta_recent_minus_baseline_km3_year": recent - base,
                     "mean_2011_2020_km3_year": common,
                     "delta_2011_2020_minus_baseline_km3_year": common - base})
    result = pd.DataFrame(rows)
    reference = float(result.loc[result.method == "monthly_ols", "delta_recent_minus_baseline_km3_year"].iloc[0])
    result["delta_change_vs_original_km3_year"] = result.delta_recent_minus_baseline_km3_year - reference
    return result


def budget_sensitivity(monthly: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    # Match the main paper's homogeneous non-Volga definition, not its mixed composite.
    cols = [f"inflow_{k}_km3_calibrated_proxy" for k in ("kura_aras", "ural", "terek", "sulak", "sefirdroor")]
    cols += ["runoff_atrek_km3_proxy", "runoff_emba_km3_proxy"]
    nonvolga = monthly[cols].sum(axis=1, min_count=len(cols))
    fixed = pd.DataFrame({"storage": annual_sum(monthly.caspian_storage_change_km3, False),
                          "pe": annual_sum(monthly.pe_sea_km3, False),
                          "nonvolga": annual_sum(nonvolga)})
    rows = []
    for method in METHODS:
        for start, end in EPOCHS:
            s, pe, nv = (complete_mean(fixed[c], start, end) for c in ["storage", "pe", "nonvolga"])
            q = complete_mean(annual[method], start, end)
            rows.append({"method": method, "period": f"{start}-{end}",
                         "storage_change_km3_year": s, "sea_pe_km3_year": pe,
                         "nonvolga_km3_year": nv, "volga_km3_year": q,
                         "residual_km3_year": s - pe - nv - q})
    result = pd.DataFrame(rows)
    for period in result.period.unique():
        z = result.loc[result.period == period].set_index("method")
        reference = z.loc["monthly_ols"]
        np.testing.assert_allclose(z.residual_km3_year - reference.residual_km3_year,
                                   -(z.volga_km3_year - reference.volga_km3_year), atol=1e-10)
    return result


def save_csv(frame: pd.DataFrame, name: str, index: bool = False) -> None:
    frame.to_csv(OUT / name, index=index, float_format="%.9f")


def make_figures(annual, published, selected, scores, terminal, epochs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), layout="constrained")
    shown = list(dict.fromkeys(["monthly_ols", "annual_ols", "annual_recent15", selected]))
    palette = {"monthly_ols": "#cc6b21", "annual_ols": "#3374ad", "annual_recent15": "#a08028", selected: "#138267"}
    for ax, first, last in [(axes[0], 1979, 2025), (axes[1], 2011, 2020)]:
        for method in shown:
            q = annual.loc[first:last, method]
            ax.plot(q.index, q, color=palette[method], lw=1.8,
                    label=LABELS[method] + (" (selected)" if method == selected else ""))
        if first < 2010:
            obs = annual.loc[first:2010, "observed_km3_year"]
            ax.plot(obs.index, obs, color="#303030", lw=1, label="GRDC observations (to 2010)")
            ax.axvline(2010.5, color="gray", ls=":", lw=1)
        ax.plot(published.year, published.observed_km3_year, "o--", color="#8b4587",
                ms=4, lw=1, label="Published annual values (digitized)")
        ax.set(xlim=(first - .5, last + .5), ylabel="Annual discharge (km³/year)")
        ax.grid(alpha=.2)
    axes[0].set_title("Volga calibration sensitivity: original and alternative annual estimates", loc="left", pad=12)
    axes[0].legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
    axes[1].set(title="2011–2020 literature comparison: not used for fitting or selection", xlabel="Calendar year")
    fig.savefig(OUT / "annual_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), layout="constrained")
    labels = [LABELS[m] for m in METHODS]
    colors = ["#138267" if m == selected else "#8192a3" for m in METHODS]
    values = [scores.set_index("method").loc[list(METHODS), "rmse_km3_year"],
              terminal.set_index("method").loc[list(METHODS), "rmse_km3_year"],
              epochs.set_index("method").loc[list(METHODS), "delta_recent_minus_baseline_km3_year"]]
    titles = ["Development: 1990–2004\n14 complete test years",
              "Terminal test: 2005–2010\n6 years excluded from selection",
              "2018–2025 minus 1993–2002\nHomogeneous reconstruction"]
    for i, (ax, vals, title) in enumerate(zip(axes, values, titles)):
        ax.barh(np.arange(len(METHODS)), vals, color=colors)
        ax.set_yticks(np.arange(len(METHODS)), labels if i == 0 else [""] * len(METHODS))
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11, pad=12)
        ax.set_xlabel("RMSE (km³/year)" if i < 2 else "Change (km³/year)")
        ax.axvline(0, color="gray", lw=.8)
        ax.grid(axis="x", alpha=.2)
        ax.margins(x=.2)
        if i == 2:
            ax.set_xlim(float(min(vals)) - 12, 6)
        for y, v in enumerate(vals):
            ax.annotate(f"{v:.1f}", (v, y), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    fig.suptitle("Green identifies the development-selected method; model spread is not a confidence interval", fontsize=11)
    fig.savefig(OUT / "validation_and_epoch_sensitivity.png", dpi=180)
    plt.close(fig)


def write_report(selected, scores, terminal, post, epochs, historical, budgets, flags, coefficients):
    def table(frame, columns):
        lines = ["| " + " | ".join(label for _, label in columns) + " |",
                 "|" + "---|" * len(columns)]
        for _, row in frame.iterrows():
            vals = [LABELS[row[c]] if c == "method" else
                    (f"{row[c]:.2f}" if pd.notna(row[c]) else "n.a.") for c, _ in columns]
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)
    sm, om = post.set_index("method").loc[selected], post.set_index("method").loc["monthly_ols"]
    se, oe = epochs.set_index("method").loc[selected], epochs.set_index("method").loc["monthly_ols"]
    st, ot = terminal.set_index("method").loc[selected], terminal.set_index("method").loc["monthly_ols"]
    reduction = 100 * (1 - abs(se.delta_recent_minus_baseline_km3_year) / abs(oe.delta_recent_minus_baseline_km3_year))
    outcome = ("The selected alternative improves the terminal historical RMSE."
               if st.rmse_km3_year < ot.rmse_km3_year else
               "The selected method does not improve the terminal historical RMSE over the original architecture.")
    outside = flags.loc[(flags.method == selected) & flags.outside_training_annual_runoff_range & (flags.year >= 2011), "year"].tolist()
    margin = scores.iloc[1].rmse_km3_year - scores.iloc[0].rmse_km3_year
    recent = post.set_index("method").loc["annual_recent15"]
    sb = budgets.loc[budgets.method == selected].set_index("period")
    ob = budgets.loc[budgets.method == "monthly_ols"].set_index("period")
    residual_old = ob.loc["2018-2025", "residual_km3_year"] - ob.loc["1993-2002", "residual_km3_year"]
    residual_new = sb.loc["2018-2025", "residual_km3_year"] - sb.loc["1993-2002", "residual_km3_year"]
    body = f"""# Alternative Volga methodology: results

## Main finding

The development-selected method is **{LABELS[selected]}** (`{selected}`).
Selection uses only rolling-origin annual errors before 2005, not the terminal
historical test, post-2010 values, or water-budget residuals. {outcome}

The homogeneous recent-minus-baseline Volga contrast changes from
**{oe.delta_recent_minus_baseline_km3_year:.1f} to {se.delta_recent_minus_baseline_km3_year:.1f} km³/year**
(2018–2025 minus 1993–2002). Its absolute size is {reduction:.1f}% smaller
under this method. This is a method sensitivity, not a newly validated causal attribution.

In 2011–2020, the selected reconstruction averages **{sm.predicted_mean_km3_year:.1f} km³/year**,
versus **{om.predicted_mean_km3_year:.1f}** originally, **244.3** from the frozen digitization,
and **245.4** printed in the source table. Compared with the digitized values,
RMSE changes from **{om.rmse_km3_year:.1f} to {sm.rmse_km3_year:.1f} km³/year** and bias from
**{om.bias_km3_year:+.1f} to {sm.bias_km3_year:+.1f} km³/year**.
Those values do not establish accuracy in 2021–2025.

The selection margin is only **{margin:.2f} km³/year RMSE** over the runner-up.
The recent-15-year annual fit performs better in the terminal test and has a
lower post-2010 RMSE ({recent.rmse_km3_year:.1f}), yet implies a **larger** epoch decline
({epochs.set_index('method').loc['annual_recent15', 'delta_recent_minus_baseline_km3_year']:.1f}).
It is reported, not promoted after seeing the later tests. There is no decisive,
fully validated winner, and the smaller selected-method decline is not a corrected truth.

## What changed, and what did not

The original regression mixes the seasonal runoff/discharge relationship with
the response to annual variation. The alternatives either calibrate directly on
annual volumes, separate monthly seasonality, or limit the fitting history to a
fixed recent window. No recent observations were used as an offset or training
target. No calendar-time trend was extrapolated. All alternatives remain empirical
ERA5-Land proxies without explicit routing or reservoir-operation information.

No final predictions required clipping. At annual resolution every runoff-based
candidate therefore reduces algebraically to Q_y = A + b R_y, with different
intercepts A and response slopes b. Their 2011–2020 correlations are identical by
construction. These are calibration sensitivities using one shared forcing,
not independent hydrological reconstructions. A different b rescales the inferred
change; it does not provide new evidence that ERA5-Land's long-term change is real.

{table(coefficients, [('method','Method'), ('annual_intercept_km3_year','A (km³/year)'), ('slope','b')])}

Original calibration inputs, manuscript formats and reused earlier validation tables
are hash-protected. This experiment creates a separate set of annual outputs only.
It does not overwrite the monthly pipeline or invent a monthly distribution for
annual estimates. Scientific-table checks retain units, missingness and provenance.

## Historical validation

Development folds train through 1989/1994/1999 and predict 1990–1994/1995–1999/
2000–2004, respectively. Missing 1991 is excluded: 14 complete observed test years.
Each method is refitted from the past at every fold, including the original
architecture. Pooled annual RMSE determines the selection, with no later reselection.

{table(scores, [('method','Method'), ('rmse_km3_year','Development RMSE'), ('bias_km3_year','Bias'), ('pearson_r','r'), ('nse','NSE')])}

For the terminal test, all fits stop at 2004; 2005–2010 is excluded from selection.
These are new calculations, but this historical interval has been inspected in
earlier audits, so it is not a pristine blinded test.

{table(terminal, [('method','Method'), ('rmse_km3_year','2005–2010 RMSE'), ('bias_km3_year','Bias'), ('pearson_r','r'), ('nse','NSE')])}

## Post-2010 comparison after final fitting

Full-history methods fit 31 complete observed years in 1979–2010 (372 months),
excluding 1991. The fixed recent-window method fits 1996–2010 (15 years).
All methods use their single final fit for both baseline and recent epochs.

{table(post, [('method','Method'), ('predicted_mean_km3_year','2011–2020 mean'), ('bias_km3_year','Bias'), ('rmse_km3_year','RMSE'), ('pearson_r','r'), ('predicted_trend_km3_year_per_year','Trend')])}

The bias improvement has a tradeoff: after removing mean bias, the selected
method's RMSE is **{sm.centered_rmse_km3_year:.1f}**, versus **{om.centered_rmse_km3_year:.1f}** originally.
Its predicted/observed standard-deviation ratio is {sm.predicted_observed_std_ratio:.2f},
versus {om.predicted_observed_std_ratio:.2f} originally, so it compresses interannual
variability more. The digitized observed slope is +{sm.observed_trend_km3_year_per_year:.2f},
versus +{om.predicted_trend_km3_year_per_year:.2f} originally and
+{sm.predicted_trend_km3_year_per_year:.2f} for the selected method.
Better mean agreement is not better performance on every aspect of the series.

Volumes and errors are km³/year. Trends are km³/year per year. Correlation does
not test agreement in magnitude. Trends here are descriptive, without significance
or equivalence claims. Post-2010 observations were excluded from numerical fitting
and selection, but the experiment was motivated by an already-known mismatch.
Do not describe it as a fresh independent validation of model development.

Source: Koronkevich et al. (2023), Figure 1 and Table 1,
https://doi.org/10.31857/S2587556623060092. Reuse the unchanged extraction and
source qualifications in `../volga_post2010_validation/REPORT.md`. Figure values
are approximate, calendar years are assumed, and exact gauge identity/revisions
are unresolved. No naturalized or downstream series is mixed in. The discrepancy
between the digitized and printed means is retained, not corrected away.

![Annual reconstruction comparison](annual_comparison.png)

## Does the main result change?

{table(epochs, [('method','Method'), ('baseline_1993_2002_km3_year','1993–2002 mean'), ('recent_2018_2025_km3_year','2018–2025 mean'), ('delta_recent_minus_baseline_km3_year','Recent minus baseline')])}

A constant climatology has zero change by construction; it is a benchmark, not
evidence that physical discharge was constant. Model spread is not a confidence
interval. The saved original series is used, after verifying the independently
refitted original equation reproduces it within CSV precision.

![Validation and epoch comparison](validation_and_epoch_sensitivity.png)

The separate budget table changes only homogeneous Volga discharge. Storage,
ERA5 sea P-E and homogeneous non-Volga proxies stay fixed. Residual changes are
the negative of Volga changes, verified numerically. The recent-minus-baseline
residual changes from {residual_old:+.1f} to {residual_new:+.1f} km³/year.
A smaller residual is not
proof that the new model is physically correct. Atmospheric-product disagreement
and weak non-Volga reconstruction are not repaired by this experiment.

## Remaining limitations and checks

- Original annual post-2010 gauge records are still needed, especially 2021–2025.
- Selected-method annual runoff outside its training range after 2010: {outside or 'none'}.
  Even in-range annual runoff does not prove unchanged regulation or other conditions.
- The terminal test is only six years; the future application extends fifteen years.
- Complete-year aggregation excludes 2026. Missing 1991 is not interpolated.
- Regression fits, matched-year metrics, no-leakage behavior, epoch differences,
  clipping, and budget signs are covered by automated tests. An independent numerical
  implementation checks regression coefficients and reported statistics.
- No confidence interval is reported here: coefficient, forcing, source and model
  selection uncertainties are not jointly estimated. Passing software tests cannot
  establish error-free science or confirm the physical mechanism.

## Reproduce

```sh
MPLCONFIGDIR=/private/tmp/caspian-volga-mpl /opt/miniconda3/envs/ds/bin/python -m unittest discover -s tests -p 'test_volga_alternatives.py' -v
MPLCONFIGDIR=/private/tmp/caspian-volga-mpl /opt/miniconda3/envs/ds/bin/python experiment_volga_alternatives.py
/opt/miniconda3/envs/ds/bin/python verify_volga_alternatives.py
```

The fixed protocol is `../../docs/volga_alternative_methodology/PROTOCOL.md`.
Detailed CSV tables include every candidate, fold prediction, training range,
historical trend diagnostic and homogeneous budget sensitivity. `audit.json`
records the selection, input preservation, and output hashes.
The separate verifier imports neither this experiment nor its numerical libraries.
It independently refits each method with Python's standard-library regression,
then checks exported predictions and headline statistics.
"""
    (OUT / "REPORT.md").write_text(body)


def main():
    frozen = check_frozen()
    monthly = pd.read_csv(ROOT / "output/caspian_master_monthly_dataset.csv", parse_dates=["date"]).set_index("date")
    validate_months(monthly.index)
    if monthly.loc[monthly.index.year > 2010, OBS].notna().any():
        raise ValueError("Unexpected post-2010 observations in calibration input")
    selected, scores, fold_metrics, dev_predictions, dev_models = select_development(monthly)
    terminal, terminal_predictions, terminal_models = evaluate_window(monthly, 2004, 2005, 2010)
    # Model identity is locked before opening any literature comparison values.
    annual = pd.DataFrame({"observed_km3_year": annual_sum(monthly[OBS]),
                           "runoff_km3_year": annual_sum(monthly[RAW])})
    model_records, flags, historical = [], [], []
    for method in METHODS:
        model = fit_method(monthly, method, 2010)
        pred = predict_annual(model, monthly)
        annual[method] = pred.prediction_km3_year
        model_records.append(asdict(model))
        flags.append(pred.reset_index().assign(method=method))
        overlap = annual.loc[model.train_years]
        historical.append({"method": method, **paired_metrics(overlap.index, overlap.observed_km3_year, overlap[method])})
    reference = annual_sum(monthly[ORIGINAL])
    match = annual.monthly_ols.notna() & reference.notna()
    max_diff = float((annual.loc[match, "monthly_ols"] - reference.loc[match]).abs().max())
    if max_diff > 1e-5:
        raise AssertionError(f"Original equation reproduction failed: {max_diff}")
    annual["monthly_ols"] = reference
    annual["complete_runoff_year"] = annual.runoff_km3_year.notna()
    published = pd.read_csv(ROOT / "output/volga_post2010_validation/published_annual_digitized.csv")
    if published.year.tolist() != list(range(2011, 2021)) or published.source_id.nunique() != 1:
        raise ValueError("Unexpected literature source/year coverage")
    printed = pd.read_csv(ROOT / "output/volga_post2010_validation/printed_value_crosschecks.csv")
    mean_row = printed.loc[printed.evidence == "printed_2011_2020_mean", "published_km3_year"]
    if len(mean_row) != 1 or float(mean_row.iloc[0]) != 245.4:
        raise ValueError("Unexpected printed mean control")
    printed_mean = float(mean_row.iloc[0])
    # The table mean is a separate control, not used to shift digitized observations.
    post = pd.DataFrame([{"method": method,
                          **paired_metrics(published.year, published.observed_km3_year,
                                           annual.loc[published.year, method])}
                         for method in METHODS])
    post["printed_mean_2011_2020_km3_year"] = printed_mean
    post["bias_vs_printed_mean_km3_year"] = post.predicted_mean_km3_year - printed_mean
    epochs = epoch_contrasts(annual)
    budget = budget_sensitivity(monthly, annual)
    flags = pd.concat(flags, ignore_index=True)
    if flags.year.isna().any() or flags.duplicated(["method", "year"]).any():
        raise AssertionError("Invalid year keys in prediction diagnostics")
    coefficients = pd.DataFrame([{
        "method": m["method"], "slope": m["slope"],
        "annual_intercept_km3_year": (sum(m["month_intercepts"].values()) if m["method"] == "monthly_anomaly"
                                       else m["intercept"] * (12 if m["method"] == "monthly_ols" else 1)),
        "no_clipping_on_output_years": bool(flags.loc[flags.method == m["method"], "n_clipped_values"].sum() == 0),
    } for m in model_records])
    OUT.mkdir(parents=True, exist_ok=True)
    for data, filename in [(scores, "development_scores.csv"), (fold_metrics, "development_folds.csv"),
                           (dev_predictions, "development_predictions.csv"), (terminal, "terminal_metrics.csv"),
                           (terminal_predictions, "terminal_predictions.csv"), (post, "post2010_metrics.csv"),
                           (epochs, "epoch_changes.csv"), (budget, "budget_sensitivity.csv"),
                           (flags, "prediction_range_and_clipping.csv"),
                           (coefficients, "annual_response_coefficients.csv"),
                           (pd.DataFrame(historical), "historical_fit_diagnostics.csv")]:
        save_csv(data, filename)
    save_csv(annual, "annual_reconstructions.csv", index=True)
    parameters = {"development": dev_models, "terminal": terminal_models, "final": model_records}
    (OUT / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")
    make_figures(annual, published, selected, scores, terminal, epochs)
    write_report(selected, scores, terminal, post, epochs, historical, budget, flags, coefficients)
    after = check_frozen()
    audit = {"selected_method": selected, "selection_metric": "pooled annual development RMSE",
             "development_folds": FOLDS, "terminal_test": [2005, 2010],
             "post2010_used_for_training_or_selection": False,
             "retrospective_not_blinded": True, "original_reproduction_max_abs_km3_year": max_diff,
             "negative_runoff_slopes": [m for m in dev_models + terminal_models + model_records if m["slope"] < 0],
             "incomplete_2026_excluded": bool(annual.loc[2026, list(METHODS)].isna().all()),
             "frozen_inputs_unchanged": frozen == after, "frozen_input_sha256": after,
             "protocol_sha256": sha256(DOCS / "PROTOCOL.md"), "script_sha256": sha256(Path(__file__)),
             "output_sha256": {p.name: sha256(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "audit.json"}}
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Selected:", selected)
    print(scores[["method", "rmse_km3_year", "bias_km3_year"]].to_string(index=False))
    print("Terminal test:")
    print(terminal[["method", "rmse_km3_year", "bias_km3_year"]].to_string(index=False))
    print("Post-2010:")
    print(post[["method", "predicted_mean_km3_year", "rmse_km3_year", "bias_km3_year"]].to_string(index=False))
    print(epochs.to_string(index=False))
    print("Frozen inputs and manuscript unchanged:", frozen == after)


if __name__ == "__main__":
    main()

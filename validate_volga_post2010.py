#!/usr/bin/env python3
"""Frozen-model, literature-based Volga check. No calibration or source splicing.

The annual series is digitized, NOT original gauge data. The exact printed
2011-2020 mean is a separate control, never an offset applied to the graph.
Run with the project's ds Python environment; see docs/volga_validation/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage, stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/volga_post2010_validation"
MANIFEST = ROOT / "docs/volga_validation/frozen_inputs.json"
KORON_DOI = "https://doi.org/10.31857/S2587556623060092"
SHIKUNOV_URL = "https://ns.jvolsu.com/index.php/ru/component/attachments/download/936"
PREDICTION = "inflow_volga_km3_calibrated_proxy"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_frozen_inputs(root: Path = ROOT) -> dict:
    manifest = json.loads((root / MANIFEST.relative_to(ROOT)).read_text())
    for name, expected in manifest["sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Frozen input changed: {name}. Review provenance; do not silently refit.")
    return manifest


def annual_complete(monthly: pd.Series) -> pd.DataFrame:
    """Sum monthly volumes, retaining missing/incomplete years as NaN, never zero."""
    if not isinstance(monthly.index, pd.DatetimeIndex) or monthly.index.hasnans:
        raise ValueError("Valid calendar dates required")
    if monthly.index.to_period("M").duplicated().any():
        raise ValueError("Duplicate calendar month")
    if not monthly.index.is_monotonic_increasing:
        raise ValueError("Monthly dates must be sorted")
    values = monthly.to_numpy(dtype=float)
    if np.isinf(values).any() or np.any(values[np.isfinite(values)] < 0):
        raise ValueError("Volumes must be finite nonnegative numbers or missing")
    group = monthly.groupby(monthly.index.year)
    result = pd.DataFrame({"reconstructed_km3_year": group.sum(min_count=12),
                           "valid_months": group.count()})
    result.index.name = "year"
    result["complete_year"] = result.valid_months.eq(12)
    result.loc[~result.complete_year, "reconstructed_km3_year"] = np.nan
    return result


def digitize_koronkevich(source: Path) -> pd.DataFrame:
    """Recover ten visually verified final annual markers in Figure 1, p. 827.

    The raster is embedded in a PDF with vector y-axis ticks. Assign years by
    the stated final year 2020 and ten consecutive final markers, not by
    optimizing alignment against either observations or model output.
    """
    with fitz.open(source) as doc:
        page = doc[2]
        matches = [x for x in page.get_images() if x[2:4] == (1572, 964)]
        if len(matches) != 1:
            raise ValueError("Unexpected source chart; inspect before extraction")
        xref = matches[0][0]
        pix = fitz.Pixmap(fitz.csRGB, fitz.Pixmap(doc, xref))
        pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        rgb = pixels.astype(int)
        blue = ((rgb[:, :, 2] > rgb[:, :, 0] + 35)
                & (rgb[:, :, 2] > rgb[:, :, 1] + 15) & (rgb[:, :, 0] < 130))
        yy, xx = np.ogrid[-4:5, -4:5]
        # Opening separates the thick point markers from thin connecting lines.
        opened = ndimage.binary_opening(blue, structure=xx * xx + yy * yy <= 16)
        labels, n = ndimage.label(opened)
        centers = np.asarray(ndimage.center_of_mass(opened, labels, range(1, n + 1)))
        centers = centers[centers[:, 1] > 1445]
        centers = centers[np.argsort(centers[:, 1])]
        if len(centers) != 10 or not np.all((np.diff(centers[:, 1]) > 8)
                                         & (np.diff(centers[:, 1]) < 14)):
            raise ValueError("Final ten annual markers not uniquely recovered")
        rectangle = page.get_image_rects(xref)[0]
        # ndimage centers use integer pixel indices; add half a pixel to map
        # sample centers (not upper pixel edges) into the PDF image rectangle.
        y_pdf = rectangle.y0 + (centers[:, 0] + .5) * rectangle.height / pix.height
        # Native PDF points, read from the 100 and 400 km3 ticks on this page.
        axis_100, axis_400 = 346.3150329589844, 75.90802001953125
        q = 100 + (axis_100 - y_pdf) * 300 / (axis_100 - axis_400)
        frame = pd.DataFrame({
            "year": np.arange(2011, 2021), "observed_km3_year": np.round(q, 1),
            "source_id": "koronkevich_2023_fig1",
            "source_url": KORON_DOI, "source_page": 827,
            "location": "Volga at Volgograd; gauge identifier not stated",
            "time_basis": "annual; interpreted as calendar year",
            "extraction": "digitized_published_observations",
            "x_pixel": centers[:, 1], "y_pixel": centers[:, 0],
            "digitization_sensitivity_km3": 3.0,
        })
        # QA image contains only source evidence plus annotated recovered markers.
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.imshow(pixels, aspect="auto")
        ax.scatter(centers[:, 1], centers[:, 0], s=110, facecolors="none",
                   edgecolors="#c23c30", linewidths=1)
        for year, (y, x) in zip(frame.year, centers):
            ax.annotate(str(year), (x, y), xytext=(-4, -15), textcoords="offset points",
                        fontsize=9, rotation=45, ha="right")
        ax.set_xlim(1435, 1570)
        ax.set_ylim(840, 335)
        ax.set_title("Extraction QA: final ten markers of published Figure 1")
        ax.set_xlabel("Native image x pixel")
        ax.set_ylabel("Native image y pixel")
        fig.tight_layout()
        fig.savefig(OUT / "digitization_qa.png", dpi=180)
        plt.close(fig)
    return frame


def match_years(observed: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    obs = observed.copy()
    if obs.year.duplicated().any() or len(obs) == 0:
        raise ValueError("Require unique observed years within one source")
    if not np.isfinite(obs.year).all() or not np.equal(obs.year, np.floor(obs.year)).all():
        raise ValueError("Observed years must be integer calendar years")
    if (obs.year <= 2010).any():
        raise ValueError("Validation years must be strictly after the calibration window")
    if not np.isfinite(obs.observed_km3_year).all() or (obs.observed_km3_year < 0).any():
        raise ValueError("Missing, negative or infinite observed volumes")
    if "source_id" in obs and obs.source_id.nunique() != 1:
        raise ValueError("Do not pool sources or locations")
    paired = obs.merge(annual.reset_index(), on="year", how="left", validate="one_to_one")
    if paired.reconstructed_km3_year.isna().any():
        raise ValueError("Observed year lacks twelve reconstructed months")
    paired = paired.sort_values("year")
    paired["error_reconstructed_minus_observed_km3_year"] = (
        paired.reconstructed_km3_year - paired.observed_km3_year)
    return paired


def trend(years: np.ndarray, values: np.ndarray) -> dict:
    fit = stats.linregress(years, values)
    half = stats.t.ppf(0.975, len(years) - 2) * fit.stderr
    ci_hac = np.array([np.nan, np.nan])
    if np.all(np.diff(years) == 1):
        model = sm.OLS(values, sm.add_constant(years - years.mean())).fit(
            cov_type="HAC", cov_kwds={"maxlags": 1, "use_correction": True}, use_t=True)
        ci_hac = model.conf_int()[1]
    return {"slope": fit.slope, "ci95_low_iid": fit.slope - half,
            "ci95_high_iid": fit.slope + half, "p_iid": fit.pvalue,
            "ci95_low_hac1": ci_hac[0], "ci95_high_hac1": ci_hac[1]}


def metrics(paired: pd.DataFrame) -> dict:
    if len(paired) < 3 or paired.year.duplicated().any():
        raise ValueError("At least three unique paired years required")
    x = paired.year.to_numpy(float)
    obs = paired.observed_km3_year.to_numpy(float)
    rec = paired.reconstructed_km3_year.to_numpy(float)
    if not np.isfinite(np.r_[x, obs, rec]).all():
        raise ValueError("Metrics require finite matched pairs")
    err = rec - obs
    r = stats.pearsonr(obs, rec).statistic if obs.std() > 0 and rec.std() > 0 else np.nan
    result = {"first_year": int(x.min()), "last_year": int(x.max()), "n_years": len(x),
              "common_years": ";".join(str(int(i)) for i in x),
              "mean_observed_km3_year": obs.mean(), "mean_reconstructed_km3_year": rec.mean(),
              "pearson_r": r, "rmse_km3_year": np.sqrt(np.mean(err ** 2)),
              "bias_rec_minus_obs_km3_year": err.mean(),
              "relative_bias_percent": 100 * err.mean() / obs.mean() if obs.mean() else np.nan}
    # Regression of the paired error retains covariance between the two trends.
    for name, val in [("observed", obs), ("reconstructed", rec), ("difference", err)]:
        result.update({f"{name}_trend_{key}": value for key, value in trend(x, val).items()})
    return result


def metric_table(m: dict) -> str:
    rows = [
        ("Common period (paired years)", f"{m['first_year']}-{m['last_year']} (n={m['n_years']})"),
        ("Mean observed, digitized (km³/year)", f"{m['mean_observed_km3_year']:.1f}"),
        ("Mean reconstructed (km³/year)", f"{m['mean_reconstructed_km3_year']:.1f}"),
        ("Pearson r", f"{m['pearson_r']:.3f}"),
        ("RMSE (km³/year)", f"{m['rmse_km3_year']:.1f}"),
        ("Bias, reconstruction minus observed (km³/year)", f"{m['bias_rec_minus_obs_km3_year']:+.1f}"),
    ]
    for label, key in [("Observed trend", "observed"), ("Reconstructed trend", "reconstructed"),
                       ("Trend difference, reconstruction minus observed", "difference")]:
        rows.append((label + " (km³/year per year)",
                     f"{m[key+'_trend_slope']:+.2f} "
                     f"[{m[key+'_trend_ci95_low_iid']:+.2f}, {m[key+'_trend_ci95_high_iid']:+.2f}]"))
    return "| Metric | Value |\n|---|---:|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)


def make_figure(pair: pd.DataFrame, annual: pd.DataFrame, m: dict, pdf: bool) -> None:
    fig, ax = plt.subplots(figsize=(9.4, 5.5))
    beyond = annual.loc[2020:2025]
    ax.plot(beyond.index, beyond.reconstructed_km3_year, "--", color="#be7634", lw=1.4,
            alpha=.7, label="Reconstruction outside paired comparison")
    ax.plot(pair.year, pair.observed_km3_year, "o-", color="#254b72", lw=1.9, ms=5,
            label="Published observations (digitized; Koronkevich et al., 2023)")
    ax.plot(pair.year, pair.reconstructed_km3_year, "s-", color="#b85d19", lw=1.9, ms=4,
            label="Frozen ERA5-Land reconstruction")
    ax.axvspan(2020.5, 2025.5, color="#eeeeee", zorder=-2)
    ax.text(2023, 300, "No paired gauge validation\nfor 2021-2025", ha="center", fontsize=10)
    ax.set(xlim=(2010.5, 2025.5), ylim=(140, 315), xlabel="Calendar year",
           ylabel="Annual Volga discharge volume (km³/year)")
    ax.set_xticks(np.arange(2011, 2026, 2))
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Post-2010 Volga comparison: provisional literature check", loc="left", pad=13)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([handles[i] for i in [1, 2, 0]], [labels[i] for i in [1, 2, 0]],
              loc="upper left", bbox_to_anchor=(0, -0.18), frameon=False, fontsize=9)
    fig.subplots_adjust(left=.10, right=.98, top=.89, bottom=.29)
    fig.savefig(OUT / "volga_observed_vs_reconstructed.png", dpi=240)
    if pdf:
        fig.savefig(OUT / "volga_observed_vs_reconstructed.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    manifest = check_frozen_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(ROOT / "output/caspian_master_monthly_dataset.csv", index_col=0, parse_dates=True)
    calibration = pd.read_csv(ROOT / "output/caspian_runoff_proxy_calibration.csv").set_index("basin").loc["volga"]
    if (int(calibration["n"]) != 372 or calibration.first_month != "1979-01-01"
            or calibration.last_month != "2010-12-01"):
        raise ValueError("Unexpected calibration window")
    if master.loc[master.index.year > 2010, "volga_discharge_km3_month"].notna().any():
        raise ValueError("Post-2010 observations are present in the calibration master")
    annual = annual_complete(master[PREDICTION])
    annual.loc[2011:].to_csv(OUT / "annual_frozen_reconstruction.csv", float_format="%.6f")
    obs = digitize_koronkevich(ROOT / "data/validation/volga_post2010/volga_koronkevich2023.pdf")
    obs.to_csv(OUT / "published_annual_digitized.csv", index=False, float_format="%.6f")
    pair = match_years(obs, annual)
    pair.to_csv(OUT / "annual_matched_comparison.csv", index=False, float_format="%.6f")
    m = metrics(pair)
    m["status"] = "provisional_digitized_same_reach_not_original_gauge_series"
    m["source_url"] = KORON_DOI
    pd.DataFrame([m]).to_csv(OUT / "validation_metrics.csv", index=False, float_format="%.6f")
    table = metric_table(m)
    (OUT / "validation_table.md").write_text(table + "\n", encoding="utf-8")

    printed_mean = 245.4  # Table 1, p. 828; not derived from the chart.
    rec_mean = annual.loc[2011:2020, "reconstructed_km3_year"].mean()
    mean_gap = m["mean_observed_km3_year"] - printed_mean
    if abs(mean_gap) > 3:
        raise ValueError("Digitized mean disagrees with printed control by more than sensitivity allowance")
    exact_controls = pd.DataFrame([
        {"evidence": "printed_2011_2020_mean", "source_url": KORON_DOI, "page": 828,
         "published_km3_year": printed_mean, "reconstructed_km3_year": rec_mean,
         "difference_rec_minus_published_km3_year": rec_mean - printed_mean,
         "use": "mean only; not an annual record; no correction to digitized values"},
        {"evidence": "printed_2023_volume_context_only", "source_url": SHIKUNOV_URL, "page": 37,
         "published_km3_year": 209.6,
         "reconstructed_km3_year": annual.loc[2023, "reconstructed_km3_year"],
         "difference_rec_minus_published_km3_year": annual.loc[2023, "reconstructed_km3_year"] - 209.6,
         "use": "regional study; exact gauge not specified; excluded from matched metrics and trends"},
    ])
    exact_controls.to_csv(OUT / "printed_value_crosschecks.csv", index=False, float_format="%.6f")

    # Secondary context using the project's existing baseline, NOT a replacement
    # for the original 2018-2025 contrast and NOT added training years in metrics.
    baseline_obs = annual_complete(master["volga_discharge_km3_month"]).loc[1993:2002]
    if not baseline_obs.complete_year.all() or len(baseline_obs) != 10:
        raise ValueError("Original observed baseline is incomplete")
    base_obs_mean = baseline_obs.reconstructed_km3_year.mean()
    base_rec_mean = annual.loc[1993:2002, "reconstructed_km3_year"].mean()
    context = pd.DataFrame([
        {"series": "observed_baseline_plus_printed_post2010_mean_same_reach_assumption",
         "baseline_period": "1993-2002", "comparison_period": "2011-2020",
         "baseline_mean_km3_year": base_obs_mean, "comparison_mean_km3_year": printed_mean,
         "difference_km3_year": printed_mean - base_obs_mean},
        {"series": "homogeneous_frozen_reconstruction", "baseline_period": "1993-2002",
         "comparison_period": "2011-2020", "baseline_mean_km3_year": base_rec_mean,
         "comparison_mean_km3_year": rec_mean, "difference_km3_year": rec_mean - base_rec_mean},
    ])
    context.to_csv(OUT / "period_mean_context.csv", index=False, float_format="%.6f")

    # Worst-case sensitivity to a chosen ±3 km3 error in each digitized ordinate.
    # This is NOT a gauge measurement uncertainty or a confidence interval.
    x = pair.year.to_numpy(float)
    centered = x - x.mean()
    bound = 3 * np.abs(centered).sum() / (centered ** 2).sum()
    sensitivity = pd.DataFrame([
        {"metric": "bias_km3_year", "low": m["bias_rec_minus_obs_km3_year"] - 3,
         "high": m["bias_rec_minus_obs_km3_year"] + 3},
        {"metric": "rmse_km3_year", "low": max(0, m["rmse_km3_year"] - 3),
         "high": m["rmse_km3_year"] + 3},
        {"metric": "observed_trend_km3_year_per_year", "low": m["observed_trend_slope"] - bound,
         "high": m["observed_trend_slope"] + bound},
        {"metric": "trend_difference_km3_year_per_year", "low": m["difference_trend_slope"] - bound,
         "high": m["difference_trend_slope"] + bound},
    ])
    sensitivity.to_csv(OUT / "digitization_sensitivity_bounds.csv", index=False)
    make_figure(pair, annual, m, pdf=not args.no_pdf)

    report = f"""# Independent post-2010 Volga check

## Result and status

The available literature **does not validate the reconstruction's absolute magnitude without qualification**.
The printed 2011-2020 Volgograd mean is **{printed_mean:.1f} km³/year**, compared with
**{rec_mean:.1f} km³/year** in the frozen reconstruction: **{rec_mean-printed_mean:+.1f} km³/year
({100*(rec_mean-printed_mean)/printed_mean:+.1f}%)**. This check does not depend on graph digitization.

The annual comparison below is provisional: published observed-flow markers were digitized,
not obtained as the original gauge series. Interannual agreement is strong, but correlation does
not remove the negative bias. Both 2011-2020 linear slopes are positive, not negative, and their
95% conventional OLS intervals include zero. This short window cannot establish a sustained
post-2010 decrease, nor refute a longer baseline-to-recent decline. **2021-2025 remain unvalidated
by a matched annual gauge series**, including much of the strongest recent acceleration.

For a separate, descriptive period-mean check, the existing observed 1993-2002 baseline
averages {base_obs_mean:.1f} km³/year. The printed 2011-2020 mean is therefore
{printed_mean-base_obs_mean:+.1f} km³/year lower. The homogeneous reconstruction gives
{rec_mean-base_rec_mean:+.1f} km³/year over those same two periods. Subject to the same-reach
and calendar-year assumptions, this supports a lower decadal mean but suggests an
overstated reduction. A declining period mean and a positive within-decade slope are
compatible. **This is not the original 2018-2025 versus 1993-2002 test**, and no uncertainty
interval can be recovered from the published mean alone.

## Requested comparison table

{table}

Trend brackets are 95% t-based OLS intervals conditional on independent, constant-variance
annual residuals. HAC lag-1 intervals are also exported in validation_metrics.csv as a
dependence sensitivity, not a cure for n=10. The trend difference is fitted to paired annual
errors, preserving covariance. Neither interval includes gauge, source-definition, or
digitization uncertainty. Ten years are too few for firm trend-equivalence claims.

![Annual comparison](volga_observed_vs_reconstructed.png)

## Evidence and controls

- Koronkevich et al. (2023), Figure 1, p. 827: actual (regulated), not naturalized, flow
  at Volgograd. Its final ten annual markers supply 2011-2020. Table 1, p. 828, independently
  prints the period mean of 245.4. [Article]({KORON_DOI}).
- The digitized mean is {m['mean_observed_km3_year']:.1f}, differing from the printed mean by
  {mean_gap:+.1f} km³/year. That discrepancy is retained; the annual values were **not shifted**
  to force agreement. Native pixel coordinates, extraction code, PDF hashes, and a QA image
  are retained. A ±3 km³/year ordinate-error sensitivity reflects approximately a marker
  radius plus axis/rounding allowance. It is an assumption, not an instrument uncertainty.
  The negative bias persists across those bounds. This does not cover a wrong year or station.
- Shikunov and Ivantsova (2024), p. 37, print 209.6 km³/year for 2023, versus
  {annual.loc[2023, 'reconstructed_km3_year']:.1f} reconstructed. [Publisher PDF]({SHIKUNOV_URL}).
  Their regional description does not establish the exact gauge identifier. This is a
  separate warning, **not** an added paired year or a basis for a trend. Their plotted annual
  series is not pooled with the Koronkevich series.
- Safarov et al. (2024), Water 16, 1744, Figure 6, uses Verkhneye Lebyazhie downstream,
  not the Volgograd calibration target. [Article](https://doi.org/10.3390/w16121744).
  It is excluded from direct station validation. No fixed delta-loss offset is invented.
- Ostrovskaya and Pavlova (2026), DOI 10.37162/2618-9631-2026-1-102-122,
  also use Verkhneye Lebyazhie (1950-2023). [Publisher](https://method.meteorf.ru/publ/tr/tr399/html/05.html).
  This is a source lead for downstream context, not proof of Volgograd accuracy.

## What stayed unchanged

The 1979-2010 calibration (372 monthly pairs), its coefficients, original monthly master,
and original discharge input are byte-for-byte unchanged. Annual predictions are sums of
the **saved calibrated-proxy column**, not calculations from rounded coefficients, and never
the observation/proxy composite. Only twelve-month calendar years are admitted. The three
available months of 2026 are marked incomplete and excluded, not annualized. There is no
post-2010 refit, correction, filling, target switching, or threshold chosen to secure a pass.
SHA-256 checks run before and after the analysis and reject changed frozen inputs.

## Manuscript implication

Use the draft insertion in manuscript_insert.md, not a claim of successful independent
validation. Do not replace the existing 2018-2025 budget or extend a ten-year mean bias to
untested years. A persistent low prediction could exaggerate the inflow decline, but its
effect on the full epoch contrast requires matched original records. Confirm the gauge and
calendar convention with the data provider, obtain annual values through at least 2023
(preferably 2025), and reconcile source differences before submission. The professor's
revised manuscript was not present in the workspace, so no version of it was overwritten.

This check does not resolve non-Volga reconstruction or ERA5/NCEP atmospheric disagreement.
"""
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    insert = f"""# Draft manuscript insertion: provisional external Volga check

**Not final submission wording until original annual records, gauge identity, and year
convention are verified. Do not describe digitized values as newly obtained raw gauge data.**

### Methods

We held the original 1979-2010 Volga calibration fixed and summed its saved monthly
predictions over complete calendar years. No post-2010 observations entered fitting or
bias correction. As a preliminary external check, we digitized the 2011-2020 observed-flow
markers at Volgograd from Figure 1 of Koronkevich et al. (2023). We compared means, Pearson
correlation, RMSE, mean signed error (reconstruction minus observations), and OLS trends on
identical years. The trend difference was estimated from paired errors. The printed period
mean in Table 1 was retained as a separate extraction control. The source names Volgograd
but does not provide the gauge identifier. Accordingly, this is a same-reach literature
check rather than definitive station-matched validation.

### Results and interpretation

For 2011-2020, the digitized observed mean was {m['mean_observed_km3_year']:.1f} km³/year and the
reconstructed mean {rec_mean:.1f} km³/year (r = {m['pearson_r']:.3f}, RMSE = {m['rmse_km3_year']:.1f}
km³/year, bias = {m['bias_rec_minus_obs_km3_year']:+.1f} km³/year). The separately printed observed
mean of 245.4 km³/year implies a reconstruction deficit of {printed_mean-rec_mean:.1f} km³/year.
The observed and reconstructed slopes over this interval were respectively
{m['observed_trend_slope']:+.2f} and {m['reconstructed_trend_slope']:+.2f} km³/year per year.
Both conventional 95% trend intervals included zero. Thus the comparison supports
interannual covariation but not unbiased volume reconstruction or a sustained decrease
within 2011-2020. It does not test the full 2018-2025 acceleration interval. The magnitude
of the reconstructed recent inflow reduction remains provisional pending longer,
station-matched annual observations.

As separate descriptive context, the original observed 1993-2002 baseline mean was
{base_obs_mean:.1f} km³/year. The printed 2011-2020 mean was {base_obs_mean-printed_mean:.1f}
km³/year lower, whereas the homogeneous reconstruction decreased by
{base_rec_mean-rec_mean:.1f} km³/year over the same periods. These period means support
a reduction relative to the earlier baseline under the station-comparability assumption,
but do not verify the magnitude of the original 2018-2025 contrast.

Reference: Koronkevich, N.I.; Georgiadi, A.G.; Barabanova, E.A.; Kashutina, E.A.;
Milyukova, I.P. On the relationship of climatic and anthropogenic factors in changes
of the Volga runoff [translated title]. Izvestiya RAN, Seriya Geograficheskaya 2023,
87(6), 825-834. {KORON_DOI}
"""
    (OUT / "manuscript_insert.md").write_text(insert, encoding="utf-8")
    check_frozen_inputs()
    audit = {"frozen_inputs_unchanged": True, "refit_performed": False,
             "validation_status": m["status"], "calibration_n_months": 372,
             "calibration_first": calibration.first_month, "calibration_last": calibration.last_month,
             "common_years": pair.year.tolist(), "digitized_minus_printed_mean_km3_year": mean_gap,
             "excluded_incomplete_reconstruction_years": annual.index[~annual.complete_year].tolist(),
             "input_sha256": manifest["sha256"]}
    (OUT / "validation_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(table)
    print(f"\nPrinted-mean bias: {rec_mean - printed_mean:.3f} km3/year; inputs unchanged.")


if __name__ == "__main__":
    main()

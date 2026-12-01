"""Figure 5 package: observed vs reconstructed annual Volga discharge, 1993-2025.

Uses the frozen 1979-2010 calibration output (no refit) with the corrected ERA5-Land
inputs for Sep 2022-Feb 2024 (output/era5_land_correction_20261025). Writes the figure,
the reconstruction numbers (annual and monthly) and the validation statistics to
output/volga_post2010_validation/figure5_20261025/.

Usage: python docs/volga_validation/make_figure5.py
"""
from __future__ import annotations

import calendar
import io
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/volga_post2010_validation/figure5_20261025"
MASTER = ROOT / "output/era5_land_correction_20261025/input_correction_only/caspian_master_monthly_dataset.csv"
MASTER_ORIGINAL = ROOT / "output/caspian_master_monthly_dataset.csv"
PROF_ZIP = ROOT / "prof_sent/ALL_DIGITIZED_CASPIAN_VOLGA_SERIES_CSV_PACKAGE.zip"
REGISTER = ROOT / "data/validation/external_observations/volga_volgograd_annual.csv"
COLORS = {"grdc": "#2b2b2b", "published": "#2a78d6", "reconstruction": "#eb6834"}


def seconds(year: int) -> int:
    return (366 if calendar.isleap(year) else 365) * 86400


def complete_annual(monthly: pd.Series) -> pd.Series:
    g = monthly.groupby(monthly.index.year).agg(["sum", "count"])
    return g["sum"][g["count"] == 12]


def load():
    master = pd.read_csv(MASTER, index_col=0, parse_dates=True)
    rec_full = master["inflow_volga_km3_calibrated_proxy"]
    original = pd.read_csv(MASTER_ORIGINAL, index_col=0, parse_dates=True)["inflow_volga_km3_calibrated_proxy"]
    grdc = pd.read_csv(ROOT / "data/discharge/volga_discharge_monthly.csv", parse_dates=["date"]).set_index("date")
    grdc_full = grdc.volga_discharge_m3s * grdc.index.days_in_month * 86400 / 1e9
    calib = pd.DataFrame({"obs": complete_annual(grdc_full.loc["1979":"2010"]),
                          "rec": complete_annual(rec_full.loc["1979":"2010"])})
    rec_m, grdc_m = rec_full.loc["1993":"2025"], grdc_full.loc["1993":"2010"]
    with zipfile.ZipFile(PROF_ZIP) as z:
        lit = pd.read_csv(io.BytesIO(z.read("Master_Annual_Long.csv")), encoding="utf-8-sig")
    w = lit.pivot_table(index="Year", columns="Series_ID", values="Value")
    popov = pd.Series({y: q * seconds(y) / 1e9 for y, q in w.POPOV_Q.dropna().items()})
    composite = pd.concat([w.VOLGA_Q_HR.loc[1993:2021], w.GKS25_Q.loc[2022:2024]])
    register = pd.read_csv(REGISTER).set_index("year")
    annual = pd.DataFrame({
        "reconstruction_km3": complete_annual(rec_m),
        "reconstruction_original_inputs_km3": complete_annual(original.loc["1993":"2025"]),
        "observed_grdc_km3": complete_annual(grdc_m),
        "published_composite_km3": composite,
        "lahijani_2023_km3": w.VOLGA_Q_HR,
        "ginzburg_2025_km3": w.GKS25_Q,
        "popov_pavlova_2025_km3": popov,
        "yearbook_tailwater_km3": register.best_estimate_km3.loc[2011:2025],
        "yearbook_basis": register.basis.loc[2011:2025],
    }).sort_index().loc[1993:2025]
    annual.index.name = "year"
    annual.insert(1, "reconstruction_m3s", [annual.reconstruction_km3[y] * 1e9 / seconds(y) for y in annual.index])
    annual["composite_source"] = ["Ginzburg et al. 2025" if y >= 2022 else "Lahijani et al. 2023" for y in annual.index]
    annual.loc[annual.published_composite_km3.isna(), "composite_source"] = ""
    monthly = pd.DataFrame({"reconstruction_km3_month": rec_m, "observed_grdc_km3_month": grdc_m})
    days = monthly.index.days_in_month.to_numpy() * 86400
    monthly["reconstruction_m3s"] = monthly.reconstruction_km3_month * 1e9 / days
    monthly["observed_grdc_m3s"] = monthly.observed_grdc_km3_month * 1e9 / days
    monthly.index.name = "month"
    return annual, monthly, calib


def trend(years, values):
    lr = stats.linregress(years, values)
    half = stats.t.ppf(0.975, len(values) - 2) * lr.stderr
    return lr.slope, lr.slope - half, lr.slope + half


def validate(label, obs, rec, years, baseline=None):
    j = pd.concat([obs.rename("obs"), rec.rename("rec")], axis=1).loc[years[0]:years[1]].dropna()
    e = j.rec - j.obs
    row = {"comparison": label, "years": f"{j.index.min()}-{j.index.max()}", "n": len(j),
           "mean_observed": j.obs.mean(), "mean_reconstructed": j.rec.mean(), "bias_rec_minus_obs": e.mean(),
           "rmse": np.sqrt((e ** 2).mean()), "pearson_r": np.corrcoef(j.obs, j.rec)[0, 1],
           "nse": 1 - (e ** 2).sum() / ((j.obs - j.obs.mean()) ** 2).sum()}
    for name, s in (("observed", j.obs), ("reconstructed", j.rec), ("difference", e)):
        row[f"trend_{name}"], row[f"trend_{name}_ci_low"], row[f"trend_{name}_ci_high"] = trend(j.index.values, s.values)
    if baseline is not None:
        base_obs = (baseline if isinstance(baseline, pd.Series) else obs).loc[1993:2002]
        for a0, a1 in ((2011, 2017), (2018, 2024)):
            row[f"bias_{a0}_{a1}"] = e.loc[a0:a1].mean()
            row[f"change_{a0}_{a1}_observed"] = obs.loc[a0:a1].mean() - base_obs.mean()
            row[f"change_{a0}_{a1}_reconstructed"] = rec.loc[a0:a1].mean() - rec.loc[1993:2002].mean()
    return row


def figure(annual, primary):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.axvspan(2010.5, 2025.5, color="#f1f1ee", zorder=0)
    ax.axvline(2010.5, color="#6b6b68", ls="--", lw=1)
    ax.text(2010.3, 342, "End of calibration\n(1979–2010)", ha="right", va="top", fontsize=8, color="#52514e")
    ax.text(2010.7, 342, "Independent evaluation\n(no refit)", ha="left", va="top", fontsize=8, color="#52514e")
    a = annual
    ax.plot(a.index, a.observed_grdc_km3, color=COLORS["grdc"], lw=1.5, marker="o", ms=4.5,
            label="Observed, GRDC Volgograd (calibration target)", zorder=3)
    pub = a.published_composite_km3.dropna()
    ax.plot(pub.index, pub.values, color=COLORS["published"], lw=1.2, zorder=2)
    for yrs, marker in ((range(1993, 2022), "o"), (range(2022, 2025), "^")):
        s = pub.reindex(list(yrs)).dropna()
        ax.plot(s.index, s.values, ls="none", marker=marker, ms=6.5, mfc="white", mec=COLORS["published"], mew=1.5, zorder=4)
    ax.plot(a.index, a.reconstruction_km3, color=COLORS["reconstruction"], lw=2, zorder=3)
    ax.plot(a.index, a.reconstruction_km3, color=COLORS["reconstruction"], lw=2, ls="none", marker="s", ms=3.5,
            label="ERA5-Land reconstruction (calibrated 1979–2010)", zorder=5)
    handles, labels = ax.get_legend_handles_labels()
    pub_h = [plt.Line2D([], [], color=COLORS["published"], lw=1.2, marker=m, ms=6.5, mfc="white", mew=1.5) for m in "o^"]
    rec_h = plt.Line2D([], [], color=COLORS["reconstruction"], lw=2, marker="s", ms=3.5)
    ax.legend(handles[:1] + pub_h + [rec_h],
              labels[:1] + ["Published, Lahijani et al. (2023)", "Published, Ginzburg et al. (2025)"] + labels[1:],
              loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8)
    ax.text(2010.7, 318, f"2011–2024 vs published (n = {primary['n']}): r = {primary['pearson_r']:.2f},\n"
            f"bias = {primary['bias_rec_minus_obs']:.1f}".replace("-", "−") + f" km³ yr⁻¹, RMSE = {primary['rmse']:.1f} km³ yr⁻¹",
            ha="left", va="top", fontsize=8, color="#0b0b0b")
    ax.set_xlim(1992.5, 2025.5)
    ax.set_ylim(145, 350)
    ax.set_xticks(range(1993, 2026, 2))
    ax.tick_params(labelsize=8)
    ax.set_ylabel("Annual Volga discharge (km³ yr⁻¹)", fontsize=9)
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figure5_volga_observed_vs_reconstructed.{ext}", dpi=300)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    annual, monthly, calib = load()
    rec = annual.reconstruction_km3
    rows = [
        validate("Calibration period (in-sample) vs GRDC Volgograd", annual.observed_grdc_km3, rec, (1993, 2010)),
        validate("Calibration period, same reference as post-2010 (published composite)",
                 annual.published_composite_km3, rec, (1993, 2010)),
        validate("Early calibration years (in-sample) vs GRDC Volgograd", calib.obs, calib.rec, (1979, 1992)),
        validate("Independent vs published composite (primary)", annual.published_composite_km3, rec, (2011, 2024), baseline=True),
        validate("Independent vs Popov & Pavlova 2025", annual.popov_pavlova_2025_km3, rec, (2011, 2024), baseline=True),
        validate("Independent vs Ginzburg et al. 2025", annual.ginzburg_2025_km3, rec, (2011, 2024), baseline=True),
        validate("Independent vs Roshydromet yearbooks (dam tailwater; 2011-2020 derived)",
                 annual.yearbook_tailwater_km3, rec, (2011, 2025), baseline=annual.observed_grdc_km3),
    ]
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT / "validation_statistics.csv", index=False)
    annual.round(3).to_csv(OUT / "volga_annual_1993_2025.csv")
    monthly.round(4).to_csv(OUT / "volga_monthly_1993_2025.csv")
    readme = pd.DataFrame({"item": [
        "Reconstruction", "Input correction", "Calibration", "Observed (calibration)", "Published composite", "Alternatives",
        "Yearbooks", "Units", "Validation", "Monthly"], "description": [
        "ERA5-Land surface + sub-surface runoff over the Volga basin, calibrated to observed discharge; frozen 1979-2010 coefficients, no refit and no bias adjustment.",
        "ECMWF known issue: the ERA5-Land monthly-averaged product has wrong accumulated variables (precipitation, evaporation, runoff) for Sep 2022-Feb 2024. Those months use the corrected product (monthly averages by hour of day, 00:00). reconstruction_original_inputs_km3 keeps the earlier values; they differ only in 2022-2024.",
        "Monthly OLS 1979-2010 (372 months; GRDC lacks 1991): Q_obs = 8.4136 + 0.47069 * proxy (km3/month); R2 = 0.69. "
        "Annual residuals average zero only over the whole window: positive in 1979-1992, negative in 1993-2010 (Validation sheet).",
        "GRDC 6977100, Volga at Volgograd Power Plant, monthly, ends 2010.",
        "Supplied digitized master series: Lahijani et al. 2023 Fig. 6a (CASPCOM) to 2021, Ginzburg et al. 2025 Fig. 5 for 2022-2024 (2024 from a web source cited by the paper). Compiled from the cited sources (digitized from figures; Ginzburg et al. also print their 2021-2024 values); not a homogeneous single-gauge record.",
        "Lahijani, Ginzburg and Popov & Pavlova series kept separately for sensitivity; Popov converted from m3/s with calendar-year length.",
        "Roshydromet Hydrochemical Institute yearbooks, Volgograd dam tailwater: 2011-2016 from percent of norm, 2017-2020 from the city gauge, 2021-2025 printed; 2025 preliminary; 2021 conflicts with RusHydro (215.83 km3), unresolved.",
        "km3 per year (annual) or per month; m3/s is the mean discharge over the period.",
        "Bias = reconstruction minus observation. Trend intervals are 95% OLS intervals without source or digitization uncertainty. Epoch changes use each series' own 1993-2002 mean (yearbooks use GRDC); bias_2011_2017 and bias_2018_2024 are mean biases within those years.",
        "None of the post-2010 Volga discharge sources used here is monthly, so the post-2010 evaluation is annual only."]})
    with pd.ExcelWriter(OUT / "volga_reconstruction_1993_2025.xlsx") as xl:
        readme.to_excel(xl, sheet_name="README", index=False)
        annual.round(3).to_excel(xl, sheet_name="Annual")
        monthly.round(4).to_excel(xl, sheet_name="Monthly")
        table.to_excel(xl, sheet_name="Validation", index=False)
        for ws in xl.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(60, max(len(str(c.value or "")) for c in col) + 2)
        for c in xl.book["Monthly"]["A"][1:]:
            c.number_format = "yyyy-mm"
        for c in xl.book["README"]["B"]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    figure(annual, rows[3])
    print(table[["comparison", "years", "n", "bias_rec_minus_obs", "rmse", "pearson_r", "nse"]].to_string(index=False))


if __name__ == "__main__":
    main()

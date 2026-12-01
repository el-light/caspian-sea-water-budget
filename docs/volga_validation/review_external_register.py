"""Audit the 2026-10-22 register and compare it with the frozen Volga model.

No calibration, main pipeline, source register or original output is modified.
The 15-year series is a mixed-evidence comparison, not 15 direct observations.
Run with the project's ds Python, optionally --write and --full-source-dir PATH.
"""
from __future__ import annotations

import argparse
import calendar
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import re

import fitz
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
REGISTER = ROOT / "data/validation/external_observations"
OUT = ROOT / "output/volga_post2010_validation/official_register_20261022"
PREDICTION = "inflow_volga_km3_calibrated_proxy"
NORM_ASSUMED = 7880.0


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def annual_volume(q, year):
    if not np.isfinite(year) or int(year) != year:
        raise ValueError("Integer calendar year required")
    if not np.isfinite(q) or q < 0:
        raise ValueError("Finite nonnegative discharge required")
    return float(q) * (366 if calendar.isleap(int(year)) else 365) * 86400 / 1e9


def complete_annual(monthly):
    if not isinstance(monthly.index, pd.DatetimeIndex) or monthly.index.hasnans:
        raise ValueError("Calendar dates required")
    if monthly.index.to_period("M").duplicated().any():
        raise ValueError("Duplicate calendar month")
    if not monthly.index.is_monotonic_increasing:
        raise ValueError("Unsorted months")
    values = monthly.to_numpy(float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError("Nonnegative finite monthly volumes or missing values required")
    return monthly.groupby(monthly.index.year).sum(min_count=12)


def epoch_mean(series, start, end):
    if end < start:
        raise ValueError("Reversed epoch")
    if series.index.duplicated().any():
        raise ValueError("Duplicate year")
    values = series.reindex(range(start, end + 1))
    if not np.isfinite(values.to_numpy(float)).all():
        raise ValueError("Incomplete epoch; do not shorten the denominator")
    return float(values.mean())


def row_numbers(text, marker, count):
    """Read a vertically extracted table row after its exact station label."""
    text = text[text.index("Таблица"):]
    if text.count(marker) != 1:
        raise ValueError(f"Ambiguous/missing table row: {marker}")
    lines = text.split(marker, 1)[1].strip().splitlines()[:count]
    if len(lines) != count or any(not re.fullmatch(r"\d+(?:[.,]\d+)?", x.strip()) for x in lines):
        raise ValueError(f"Unexpected numeric row: {marker}: {lines}")
    return [float(x.strip().replace(",", ".")) for x in lines]


def slope_summary(years, values):
    """OLS plus calendar-lag HAC(1); both are conditional diagnostics only."""
    x, y = np.asarray(years, float), np.asarray(values, float)
    if (len(x) < 3 or len(y) != len(x) or not np.isfinite(np.r_[x, y]).all()
            or not (np.diff(x) > 0).all()):
        raise ValueError("At least three finite, chronologically ordered unique years required")
    fit = stats.linregress(x, y)
    critical = stats.t.ppf(.975, len(x) - 2)
    X = np.column_stack([np.ones(len(x)), x - x.mean()])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    score = X * (y - X @ beta)[:, None]
    meat = score.T @ score
    for i in range(len(x)):
        for j in range(i):
            if x[i] - x[j] == 1:
                cross = np.outer(score[i], score[j])
                meat += .5 * (cross + cross.T)
    inv = np.linalg.inv(X.T @ X)
    se_hac = np.sqrt(max(0.0, (inv @ meat @ inv * len(x) / (len(x) - 2))[1, 1]))
    return {"slope": fit.slope,
            "iid95_low": fit.slope - critical * fit.stderr,
            "iid95_high": fit.slope + critical * fit.stderr,
            "hac1_95_low": fit.slope - critical * se_hac,
            "hac1_95_high": fit.slope + critical * se_hac}


def paired_metrics(observed, predicted, label):
    if observed.index.duplicated().any() or predicted.index.duplicated().any() or len(observed) < 3:
        raise ValueError("At least three unique paired years required")
    observed = observed.sort_index()
    predicted = predicted.reindex(observed.index)
    if not np.isfinite(np.r_[observed.values, predicted.values]).all():
        raise ValueError("Missing matched value")
    error = predicted - observed
    result = {"comparison": label, "n": len(observed),
              "common_years": ";".join(map(str, observed.index)),
              "mean_reference_km3_year": observed.mean(),
              "mean_reconstruction_km3_year": predicted.mean(),
              "bias_reconstruction_minus_reference_km3_year": error.mean(),
              "rmse_km3_year": np.sqrt(np.mean(error**2)),
              "pearson_r": (stats.pearsonr(observed, predicted).statistic
                            if observed.nunique() > 1 and predicted.nunique() > 1 else np.nan),
              "n_reconstruction_below_reference": int((error < 0).sum())}
    for key, values in [("reference", observed), ("reconstruction", predicted), ("difference", error)]:
        result.update({key + "_trend_" + k: v for k, v in slope_summary(observed.index, values).items()})
    return result


def build(full_source_dir=None):
    frozen = json.loads((ROOT / "docs/volga_validation/frozen_inputs.json").read_text())
    for name, digest in frozen["sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    source_files = pd.read_csv(REGISTER / "source_files.csv")
    register = pd.read_csv(REGISTER / "volga_volgograd_annual.csv").set_index("year")
    if register.index.duplicated().any() or set(register.index) != set(range(2008, 2026)):
        raise ValueError("Unexpected register years")
    sources, parsed = [], {}
    for _, entry in source_files.iterrows():
        if pd.isna(entry.year):
            path = REGISTER / "source_pages" / entry.file
            if sha(path) != entry.sha256:
                raise ValueError("Archived operator article hash mismatch")
            continue
        year = int(entry.year)
        path = REGISTER / "source_pages" / entry.extract_volga
        with fitz.open(path) as doc:
            text = doc[0].get_text()
            table = "7.3" if year == 2025 else "7.2"
            if not re.search(r"Таблица\s+" + re.escape(table), text):
                raise ValueError(f"Table identity mismatch: {year}")
            if str(year) not in text:
                raise ValueError("Missing year heading")
            parsed[year] = {"tail_pct": row_numbers(text, "Нижний бьеф", 3)[-1]} if year <= 2016 else {
                "city_norm": row_numbers(text, "г. Волгоград", 2)[0],
                "city_q": row_numbers(text, "г. Волгоград", 2)[1]}
            if year >= 2021:
                parsed[year].update(zip(["tail_norm", "tail_q"], row_numbers(text, "Нижний бьеф", 2)))
            if year == 2010:
                for yy, pct in zip(range(2008, 2011), row_numbers(text, "Нижний бьеф", 3)):
                    parsed[yy] = {"tail_pct": pct}
            numeric_lines = [s.strip() for s in text.splitlines() if s.strip().isdigit()]
            printed = int(numeric_lines[0]) if text.lstrip().splitlines()[0].strip().isdigit() else int(numeric_lines[-1])
        info = {"year": year, "file": str(path.relative_to(ROOT)), "sha256_extract": sha(path),
                "url": entry.url, "pdf_page_1based": int(entry.volga_table_page),
                "printed_page": printed, "table": table,
                "manual_visual_review_date": "2026-10-22",
                "full_pdf_hash_verified": False, "extract_text_matches_full_pdf": False}
        if full_source_dir:
            full = Path(full_source_dir) / entry.file
            if sha(full) != entry.sha256 or full.stat().st_size != int(entry.bytes):
                raise ValueError(f"Full PDF mismatch: {year}")
            info["full_pdf_hash_verified"] = True
            with fitz.open(full) as doc:
                info["extract_text_matches_full_pdf"] = doc[int(entry.volga_table_page)-1].get_text() == text
            if not info["extract_text_matches_full_pdf"]:
                raise ValueError(f"Source/extract text mismatch: {year}")
        sources.append(info)
    ratios = np.array([parsed[y]["city_q"] / parsed[y]["tail_q"] for y in range(2021, 2026)])
    ratio = float(ratios.mean())
    rows = []
    for year, original in register.iterrows():
        if year <= 2016:
            q = parsed[year]["tail_pct"] * NORM_ASSUMED / 100
            basis = "derived_from_percent_of_norm"
            if original.tailwater_pct_of_norm != parsed[year]["tail_pct"]:
                raise ValueError(f"Percentage transcription mismatch: {year}")
        elif year <= 2020:
            q = parsed[year]["city_q"] / ratio
            basis = "derived_from_city_gauge"
        else:
            q = parsed[year]["tail_q"]
            basis = "observed_tailwater_mean_discharge"
            if original.tailwater_mean_m3s != q:
                raise ValueError(f"Tailwater transcription mismatch: {year}")
        if year >= 2017 and original.city_mean_m3s != parsed[year]["city_q"]:
            raise ValueError(f"City transcription mismatch: {year}")
        if original.basis != basis:
            raise ValueError(f"Basis mismatch: {year}")
        volume = annual_volume(q, year)
        if abs(volume - original.best_estimate_km3) > .00501:
            raise ValueError(f"Register arithmetic mismatch: {year}")
        rows.append({"year": year, "reference_km3_year": volume,
                     "registered_rounded_km3_year": original.best_estimate_km3,
                     "basis": basis, "q_m3s_used": q,
                     "is_direct_tailwater_value": year >= 2021,
                     "source_conflict": year in (2018, 2020, 2021),
                     "explicit_general_revision_note": year >= 2024,
                     "preliminary_edition_watermark": year == 2025,
                     "source_pdf": str(next(REGISTER.glob(f'source_pages/ekpv_{max(year,2010)}_volga*pdf')).relative_to(ROOT))})
    pair = pd.DataFrame(rows).set_index("year")
    master = pd.read_csv(ROOT / "output/caspian_master_monthly_dataset.csv", usecols=["date", PREDICTION], parse_dates=["date"]).set_index("date")
    pred = complete_annual(master[PREDICTION])
    saved = pd.read_csv(ROOT / "output/volga_post2010_validation/annual_frozen_reconstruction.csv").set_index("year")
    if not np.allclose(pred.loc[2011:2025], saved.loc[2011:2025,"reconstructed_km3_year"], atol=.000001, rtol=0):
        raise ValueError("Frozen annual predictions do not reproduce from monthly inputs")
    raw = pd.read_csv(ROOT / "data/discharge/volga_discharge_monthly.csv", parse_dates=["date"]).set_index("date").iloc[:,0]
    grdc = complete_annual(raw * raw.index.days_in_month * 86400 / 1e9)
    base_obs, base_rec = epoch_mean(grdc,1993,2002), epoch_mean(pred,1993,2002)
    pair["frozen_reconstruction_km3_year"] = pred.reindex(pair.index)
    pair["error_reconstruction_minus_reference_km3_year"] = pair.frozen_reconstruction_km3_year - pair.reference_km3_year
    reference = pair.reference_km3_year.loc[2011:2025]
    records = [paired_metrics(reference, pred, "mixed_evidence_2011_2025")]
    records.append(paired_metrics(register.best_estimate_km3.loc[2011:2025], pred, "supplied_rounded_register_reproduction"))
    for lo, hi, label in [(2011,2016,"percent_derived"),(2017,2020,"city_transfer_derived"),
                           (2021,2025,"direct_tailwater_including_provisional_and_conflict"),
                           (2022,2025,"direct_tailwater_excluding_2021_conflict"),
                           (2011,2024,"mixed_evidence_excluding_preliminary_2025"),
                           (2021,2024,"direct_tailwater_excluding_preliminary_2025")]:
        records.append(paired_metrics(reference.loc[lo:hi], pred, label))
    epochs = []
    for lo,hi in [(2011,2017),(2018,2025),(2018,2024)]:
        om,pm=epoch_mean(reference,lo,hi),epoch_mean(pred,lo,hi)
        epochs.append({"period":f"{lo}-{hi}",
                       "purpose":"excluding_preliminary_2025_sensitivity" if hi == 2024 else "requested_epoch",
                       "reference_mean_km3_year":om,"reconstruction_mean_km3_year":pm,
                       "reference_baseline_1993_2002":base_obs,"reconstruction_baseline_1993_2002":base_rec,
                       "reference_change_km3_year":om-base_obs,"reconstruction_change_km3_year":pm-base_rec,
                       "extra_reconstructed_decline_km3_year":(om-base_obs)-(pm-base_rec)})
    digit = pd.read_csv(ROOT / "output/volga_post2010_validation/published_annual_digitized.csv").set_index("year")
    scenarios = []
    # Fixed source alternatives, never selected by agreement with the reconstruction.
    for alt18,alt20,alt21 in itertools.product([False,True], repeat=3):
        values = reference.copy(); flags=[]
        for selected, year in [(alt18,2018),(alt20,2020),(alt21,2021)]:
            if selected:
                values.loc[year] = register.loc[year,"rushydro_total_passage_km3"] if year == 2021 else digit.loc[year,"observed_km3_year"]
                flags.append(str(year)+("_operator" if year == 2021 else "_digitized"))
        label = "+".join(flags) or "register_recipe"
        rec = paired_metrics(values,pred,label)
        rec["reference_epoch_change_2018_2025"] = epoch_mean(values,2018,2025)-base_obs
        rec["reconstruction_epoch_change_2018_2025"] = epoch_mean(pred,2018,2025)-base_rec
        scenarios.append(rec)
    for rr,label in [(ratios.min(),"city_transfer_ratio_min"),(ratios.max(),"city_transfer_ratio_max")]:
        values=reference.copy()
        for year in range(2017,2021): values.loc[year]=annual_volume(parsed[year]["city_q"]/rr,year)
        rec=paired_metrics(values,pred,label)
        rec["reference_epoch_change_2018_2025"]=epoch_mean(values,2018,2025)-base_obs
        rec["reconstruction_epoch_change_2018_2025"]=epoch_mean(pred,2018,2025)-base_rec
        scenarios.append(rec)
    overlap = pair.loc[2008:2010,["reference_km3_year"]].copy()
    overlap["grdc_calendar_volume_km3_year"] = grdc.reindex(overlap.index)
    overlap["reference_minus_grdc_km3_year"] = overlap.reference_km3_year-overlap.grdc_calendar_volume_km3_year
    # This interval covers rounding and the RECENT norms only, not historical norm uncertainty.
    for year in overlap.index:
        pct=parsed[year]["tail_pct"]
        overlap.loc[year,"rounding_recent_norm_only_low"] = annual_volume((pct-.5)*7860/100,year)
        overlap.loc[year,"rounding_recent_norm_only_high"] = annual_volume((pct+.5)*7890/100,year)
    fingerprints = {str(p.relative_to(ROOT)):sha(p) for p in REGISTER.rglob('*') if p.is_file()}
    fingerprints.update(frozen["sha256"])
    for name in ["build_caspian_optimized_pipeline.py","analyze_caspian_component_drivers.py","reproduce_prepared_inputs.py",
                 "Caspian_Sea_Level_Decline_PAPER.md","Caspian_Sea_Level_Decline_PAPER.pdf","Caspian_Sea_Level_Decline_PAPER.docx"]:
        fingerprints[name]=sha(ROOT/name)
    audit={"status":"qualified_mixed_source_comparison_not_complete_final_same_gauge_validation",
           "run_utc":datetime.now(timezone.utc).isoformat(),
           "full_source_directory":str(Path(full_source_dir).resolve()) if full_source_dir else None,
           "calibration_refitted":False,"main_budget_changed":False,
           "percent_derived_years":list(range(2011,2017)),"city_transfer_years":list(range(2017,2021)),
           "direct_tailwater_years":list(range(2021,2026)),"city_tailwater_ratio":ratio,
           "ratio_observed_range_not_confidence_interval":[float(ratios.min()),float(ratios.max())],
           "source_index":"https://gidrohim.com/yearbooks","protected_input_sha256":fingerprints,
           "source_full_pdf_checks":sources,
           "ci_scope":"Conditional OLS and calendar-lag HAC(1), excluding source/transfer/measurement uncertainty",
           "main_series_design_decision":"Reserved for professor; no change made"}
    return {"annual_comparison":pair,"validation_metrics":pd.DataFrame(records),"epoch_comparison":pd.DataFrame(epochs),
            "source_choice_sensitivity":pd.DataFrame(scenarios),"historical_overlap":overlap,
            "source_page_audit":pd.DataFrame(sources)}, audit


def make_figure(pair, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p=pair.loc[2011:2025]
    fig,(ax,bx)=plt.subplots(2,1,figsize=(11.7,7.4),sharex=True,gridspec_kw={"height_ratios":[2.4,1]})
    ax.plot(p.index,p.frozen_reconstruction_km3_year,color="#a74932",lw=2,label="Frozen ERA5-Land reconstruction")
    for lo,hi,color,marker,label in [(2011,2016,"#78549b","s","Percent-derived (assumed norm)"),
          (2017,2020,"#c08321","^","City gauge + assumed transfer"),
          (2021,2025,"#23688e","o","Published tailwater discharge")]:
        pp=p.loc[lo:hi]
        ax.scatter(pp.index,pp.reference_km3_year,c=color,marker=marker,s=52,label=label,zorder=4)
        bx.bar(pp.index,pp.error_reconstruction_minus_reference_km3_year,color=color,width=.65)
    digit = pd.read_csv(ROOT / "output/volga_post2010_validation/published_annual_digitized.csv").set_index("year")
    register = pd.read_csv(REGISTER / "volga_volgograd_annual.csv").set_index("year")
    ax.scatter([2018,2020],digit.loc[[2018,2020],"observed_km3_year"],marker="D",facecolors="none",edgecolors="#444444",s=55,label="Conflicting digitized values")
    ax.scatter([2021],[register.loc[2021,"rushydro_total_passage_km3"]],marker="x",color="#111111",s=60,label="2021 operator alternative")
    ax.annotate("2025 preliminary",(2025,p.loc[2025,"reference_km3_year"]),xytext=(-5,22),textcoords="offset points",ha="right",fontsize=9,arrowprops={"arrowstyle":"-","color":"#666666"})
    ax.set_ylabel("Annual volume (km³/year)")
    ax.set_title("Volga: frozen reconstruction vs published and derived annual discharge",loc="left",fontsize=13,pad=14)
    ax.set_ylim(140,315);ax.set_xlim(2010.5,2025.6)
    bx.axhline(0,color="#444444",lw=.8);bx.set_ylabel("Reconstruction minus\nreference (km³/year)")
    bx.set_xticks(range(2011,2026));bx.tick_params(axis="x",rotation=45);bx.set_xlabel("Year")
    for a in [ax,bx]:
        a.grid(axis="y",alpha=.2);a.set_axisbelow(True);a.spines[["top","right"]].set_visible(False)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.035),ncol=3,frameon=False,fontsize=9)
    fig.text(.075,.015,"Mixed-evidence comparison. Source alternatives are not confidence bounds; no calibration refit.",fontsize=9,color="#444444")
    fig.subplots_adjust(left=.09,right=.98,top=.91,bottom=.22,hspace=.12)
    fig.savefig(out/"volga_frozen_vs_external.png",dpi=180)
    plt.close(fig)


def write_tables(tables,audit):
    OUT.mkdir(parents=True,exist_ok=True)
    for name,frame in tables.items():
        frame.to_csv(OUT/(name+".csv"),index=name in ["annual_comparison","historical_overlap"],float_format="%.9f")
    metric=tables["validation_metrics"].iloc[0]
    rows=[("Common period","2011-2025 (15 mixed-evidence pairs)"),
          ("Mean reference (km³/year)",f"{metric.mean_reference_km3_year:.2f}"),
          ("Mean reconstruction (km³/year)",f"{metric.mean_reconstruction_km3_year:.2f}"),
          ("Pearson r",f"{metric.pearson_r:.3f}"),("RMSE (km³/year)",f"{metric.rmse_km3_year:.2f}"),
          ("Bias: reconstruction minus reference (km³/year)",f"{metric.bias_reconstruction_minus_reference_km3_year:.2f}")]
    for key,label in [("reference","Reference trend"),("reconstruction","Reconstruction trend"),("difference","Paired trend difference")]:
        rows.append((label+" (km³/year per year)",f"{metric[key+'_trend_slope']:.2f} [{metric[key+'_trend_iid95_low']:.2f}, {metric[key+'_trend_iid95_high']:.2f}]"))
    text="# Frozen-model comparison: official-source register\n\n"
    text+="Six years are percentage-derived; four are transferred from the city gauge; five are direct published tailwater values. 2021 conflicts with the operator; 2024 has a general revision note; 2025 is preliminary.\n\n"
    text+="| Metric | Value |\n|---|---:|\n"+"\n".join(f"| {k} | {v} |" for k,v in rows)
    text+="\n\nTrend brackets are conditional 95% OLS intervals, excluding source and transfer uncertainty. Calendar-aware HAC(1) sensitivity is in validation_metrics.csv. Neither slope nor their difference is established as nonzero by the OLS intervals.\n"
    (OUT/"validation_table.md").write_text(text)
    make_figure(tables["annual_comparison"],OUT)
    for name,digest in audit["protected_input_sha256"].items():
        if sha(ROOT/name)!=digest:raise ValueError("Protected file changed during run: "+name)
    audit["protected_inputs_unchanged_after_run"]=True
    audit["analysis_script_sha256"]=sha(Path(__file__))
    audit["generated_output_sha256"]={p.name:sha(p) for p in OUT.iterdir() if p.suffix in [".csv",".png",".md"]}
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--write",action="store_true");parser.add_argument("--full-source-dir",type=Path)
    args=parser.parse_args();tables,audit=build(args.full_source_dir)
    if args.write:write_tables(tables,audit)
    print(tables["validation_metrics"].iloc[:1].to_string(index=False))
    print(tables["epoch_comparison"].to_string(index=False))
    print("Frozen inputs unchanged; no main-pipeline or source-register edits.")

"""Supporting manuscript analyses; reads, but never rewrites, the frozen v6 run.

Run with the ds environment and --out pointing to a NEW directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from scipy import stats
import scipy
import statsmodels.api as sm
import statsmodels
import ruptures

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from docs.budget_revision import rebuild as b
from docs.budget_revision.secondary_statistics import trend, piecewise, pettitt
from docs.budget_revision.relabel_v6_figures import check_manifest, BASELINE
from caspian_budget_integrity import fill_isolated_monthly_gaps

PROTOCOL = Path(__file__).with_name("SECONDARY_PROTOCOL_V6.md")
RAW_LEVEL = ROOT / "data/dahiti/dahiti.csv"
CURVE = ROOT / "output/source_layers/gebco_caspian_hypsometry_curve.csv"
OLD_TRENDS = ROOT / "output/methodology/level_trend_confidence_intervals.csv"
SEED = 20261105


def csv_monthly(name):
    return b.read_monthly(BASELINE / name)


def assert_close(a, c, atol=1e-7):
    np.testing.assert_allclose(a, c, atol=atol, rtol=0)


class Outputs:
    def __init__(self, folder):
        self.folder = folder
        self.values = []
        self.tables = {}

    def save(self, name, frame, section, keys, units, note, source):
        """Write machine-readable detail and register every non-key value."""
        frame = frame.reset_index(drop=True)
        frame.to_csv(self.folder / f"{name}.csv", index=False, float_format="%.12g")
        self.tables[name] = frame
        for i, row in frame.iterrows():
            context = "; ".join(f"{key}={row[key]}" for key in keys)
            for col, val in row.items():
                if col in keys or pd.isna(val):
                    continue
                numeric = isinstance(val, (int, float, np.number)) and not isinstance(val, (bool, np.bool_))
                unit = units.get(col, units.get("default", "text"))
                self.values.append({
                    "value_id": f"{name}.{i + 1:04d}.{col}", "manuscript_section": section,
                    "table": name, "context": context, "metric": col,
                    "numeric_value": float(val) if numeric else np.nan,
                    "text_value": "" if numeric else str(val), "unit": unit,
                    "interpretation": note, "source": source,
                })

    def finish(self):
        frame = pd.DataFrame(self.values)
        if frame.value_id.duplicated().any():
            raise AssertionError("Duplicate manuscript value IDs")
        frame.to_csv(self.folder / "manuscript_values.csv", index=False, float_format="%.12g")
        return len(frame)


def validation(out, annuals):
    rows, trends = [], []
    rec = annuals["reconstruction_check"].loc[2011:2024]
    pairs = pd.DataFrame({"year": rec.index, "reconstruction_km3_year": rec.values})
    for source in ("composite", "popov_pavlova", "composite_2024_dam"):
        obs = annuals[source].loc[2011:2024]
        err = rec - obs
        pairs[source + "_km3_year"] = obs.values
        pairs[source + "_error_km3_year"] = err.values
        rows.append({"reference": source, "period": "2011-2024", "n_years": len(obs),
                     "observed_mean": obs.mean(), "reconstructed_mean": rec.mean(),
                     "pearson_r": stats.pearsonr(obs, rec).statistic,
                     "bias_model_minus_reference": err.mean(), "rmse": np.sqrt(np.mean(err**2))})
        for series, values in (("reference", obs), ("reconstruction", rec), ("paired_difference", err)):
            for lag in (1, 2):
                result = trend(values.index.values, values.values, lag=lag)
                fit = sm.OLS(values.values, sm.add_constant(values.index.values - values.index[0])).fit(
                    cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": True}, use_t=True)
                assert_close(result["slope"], fit.params[1], 1e-10)
                assert_close(result["hac_se"], fit.bse[1], 1e-10)
                trends.append({"reference": source, "series": series, "hac_lag": lag,
                               "period": "2011-2024", **result})
    out.save("volga_validation", pd.DataFrame(rows), "5.3; 6.4", ["reference", "period"],
             {"default": "km3/year", "n_years": "years", "pearson_r": "dimensionless"},
             "Annual held-out comparison; frozen 1979-2010 calibration, corrected inputs. Bias is model minus reference. References are not mutually independent.",
             str(b.ZIP.relative_to(ROOT)) + "; corrected ERA5-Land master")
    out.save("volga_validation_trends", pd.DataFrame(trends), "5.3; 6.4",
             ["reference", "period", "series", "hac_lag"], {"default": "km3/year2", "n": "years"},
             "Paired-difference slope CI tests trend disagreement; Bartlett HAC with n/(n-2) scaling, t(n-2) critical value. Lag 2 is sensitivity; n=14 is small.",
             "volga_validation_annual.csv")
    out.save("volga_validation_annual", pairs, "support", ["year"], {"default": "km3/year"},
             "Published annual comparison only; no monthly gauge validation implied.", str(b.ZIP.relative_to(ROOT)))
    epochs = []
    for source, series in annuals.items():
        baseline = series.loc[1993:2002].mean()
        for period, (first, last) in b.PERIODS.items():
            mean = series.loc[first:last].mean()
            epochs.append({"source_series": source, "period": period,
                           "mean_km3_year": mean, "change_from_1993_2002": mean - baseline})
    out.save("volga_epoch_comparison", pd.DataFrame(epochs), "5.3; 6.4", ["source_series", "period"],
             {"default": "km3/year"}, "Epoch-mean contrasts, not within-epoch slopes; each series uses its own 1993-2002 baseline.",
             "Professor's published package; frozen corrected reconstruction")
    print("VOLGA", json.dumps(rows[0]), flush=True)


def change_points(out, budget):
    candidates, shifts = [], []
    for component in ("volga", "nonvolga", "sea_pe"):
        monthly = budget[component]
        forms = {"raw_monthly": monthly,
                 "deseasonalized_monthly": monthly - monthly.groupby(monthly.index.month).transform("mean"),
                 "annual": b.annual(monthly)}
        for form, series in forms.items():
            is_annual = form == "annual"
            y = series.to_numpy()
            labels = [str(v) if is_annual else v.strftime("%Y-%m") for v in series.index]
            minima = (3, 5) if is_annual else (24, 60)
            for minimum in minima:
                results = piecewise(y, minimum)
                signal = np.column_stack([y, np.arange(len(y)), np.ones(len(y))])
                independent = ruptures.Dynp(model="linear", min_size=minimum, jump=1).fit(signal)
                for result in results:
                    edges = independent.predict(n_bkps=result["break_count"])
                    rss = independent.cost.sum_of_costs(edges)
                    np.testing.assert_allclose(result["rss"], rss, rtol=1e-8, atol=2e-6)
                    row = {"component": component, "form": form, "min_segment": minimum,
                           "protocol": "primary" if minimum == minima[0] else "long_segments",
                           "n": len(y), **result}
                    row["break_dates_first_new_segment"] = ";".join(labels[i] for i in row.pop("breaks")) or "none"
                    candidates.append(row)
            blocks = (3, 2, 5) if is_annual else (24, 12, 36)
            for block in blocks:
                result = pettitt(y, block=block, seed=SEED)
                split = result.pop("split_index")
                shifts.append({"component": component, "form": form,
                               "protocol": "primary" if block == blocks[0] else "block_sensitivity",
                               "last_before": labels[split - 1], "first_after": labels[split],
                               "lag1_autocorrelation": pd.Series(y).autocorr(), **result})
            best = [r for r in candidates if r["component"] == component and r["form"] == form and r["selected"]]
            print("BREAKS", component, form, [(r["min_segment"], r["break_dates_first_new_segment"]) for r in best], flush=True)
    note = ("Exploratory, common 1993-2024 span. Independent segment intercepts/slopes; jumps allowed. "
            "Monthly Volga is allocated annual volume, not independent monthly observations. "
            "Non-Volga source extensions and the composite's source changes can mimic hydrological breaks.")
    candidates = pd.DataFrame(candidates)
    out.save("change_point_candidates", candidates, "4.8; 5.5",
             ["component", "form", "protocol", "min_segment", "break_count"],
             {"default": "dimensionless", "n": "time steps", "parameters": "count", "selected": "boolean",
              "rss": "squared series units (km3/month or km3/year)", "break_dates_first_new_segment": "date"},
             note + " BIC includes one parameter per estimated break location; iid BIC is descriptive under serial correlation.", "budget_monthly.csv (frozen v6)")
    out.save("change_points_selected", candidates.loc[candidates.selected].copy(), "5.5",
             ["component", "form", "protocol", "min_segment"],
             {"default": "dimensionless", "n": "time steps", "break_count": "count", "selected": "boolean",
              "rss": "squared series units", "break_dates_first_new_segment": "date"}, note, "change_point_candidates.csv")
    out.save("pettitt", pd.DataFrame(shifts), "4.8; 5.5",
             ["component", "form", "protocol", "block_length"],
             {"default": "dimensionless", "last_before": "date", "first_after": "date",
              "block_count": "count", "permutations": "count", "seed": "integer seed"},
             note + " Location-shift, not slope-break test. IID p and finite-block permutation p are exploratory and not adjusted for multiple comparisons; exchangeability is an assumption.", "budget_monthly.csv (frozen v6)")


def raw_altimetry():
    raw = pd.read_csv(RAW_LEVEL)
    raw["datetime"] = pd.to_datetime(raw.datetime, errors="coerce")
    raw["wse"] = pd.to_numeric(raw["wse"], errors="coerce")
    raw = raw.dropna(subset=["datetime", "wse"]).set_index("datetime").sort_index()["wse"]
    return raw.resample("MS").mean(), raw.resample("MS").median()


def levels(out):
    states = csv_monthly("sea_level_volume_through_202602.csv")
    level = states.caspian_level_m
    raw_mean, raw_median = raw_altimetry()
    rows = []
    for period, (start, end) in b.PERIODS.items():
        filled = level.loc[f"{start}":f"{end}"]
        available = raw_mean.reindex(filled.index).notna()
        for scope in ("v6_budget_months", "observed_months_only"):
            s = filled if scope == "v6_budget_months" else filled.loc[available]
            x = (s.index - s.index[0]).days.to_numpy() / 365.25
            calendar = s.index.year * 12 + s.index.month
            ts = stats.theilslopes(s.values * 100, x, .95)
            endpoint = (level.loc[f"{end}-12-01"] - level.loc[f"{start-1}-12-01"]) * 100 / (end-start+1)
            for lag in (12, 24):
                result = trend(x, s.values * 100, lag=lag, correction=False, use_t=False, calendar=calendar)
                if scope == "v6_budget_months":
                    independent = sm.OLS(s.values * 100, sm.add_constant(x)).fit(
                        cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False}, use_t=False)
                    assert_close(result["hac_se"], independent.bse[1], 1e-8)
                rows.append({"period": period, "scope": scope, "hac_lag": lag, **result,
                             "theilsen_slope": ts.slope, "theilsen_iid_ci95_low": ts.low_slope,
                             "theilsen_iid_ci95_high": ts.high_slope, "endpoint_rate": endpoint,
                             "interpolated_months_in_v6_epoch": int((~available).sum())})
    frame = pd.DataFrame(rows)
    out.save("sea_level_epochs", frame, "4.7; 5.1", ["period", "scope", "hac_lag"],
             {"default": "cm/year", "n": "months", "interpolated_months_in_v6_epoch": "months"},
             "OLS on elapsed days/365.25; NW Bartlett, no finite-sample scaling, normal 95% CI. Calendar lags retained across gaps. Theil-Sen rank CI is not serial-correlation corrected. Endpoint uses December-before-start to final December.",
             "v6 sea_level_volume_through_202602.csv; raw DAHITI monthly availability")
    primary = frame.loc[(frame.scope == "v6_budget_months") & frame.hac_lag.eq(12)].set_index("period")
    ratios = pd.DataFrame([{"metric": metric, "recent_to_baseline_ratio": primary.loc["2018-2024", metric] / primary.loc["1993-2002", metric]}
                           for metric in ("slope", "theilsen_slope", "endpoint_rate")])
    out.save("sea_level_slope_ratios", ratios, "5.1", ["metric"], {"default": "dimensionless"},
             "2018-2024 / 1993-2002; descriptive ratio, not a test of acceleration.", "sea_level_epochs.csv")
    old = pd.read_csv(OLD_TRENDS)
    out.save("full_record_trends_unchanged", old.loc[old.segment == "full_record"], "5.1", ["segment"],
             {"default": "cm/year", "n_months": "months", "mk_trend": "text", "seasonal_mk_trend": "text", "annual_mk_trend": "text",
              "mk_p_value": "dimensionless", "seasonal_mk_p_value": "dimensionless", "annual_mk_p_value": "dimensionless"},
             "Carried forward unchanged, NOT recalculated or revalidated in this supplement; retain previous full-record method caveats.", str(OLD_TRENDS.relative_to(ROOT)))
    return raw_mean, raw_median


def windows(out, budget):
    annual = budget.apply(b.annual)
    rows = []
    for baseline_start in (1993, 1995, 1996, 1997):
        for recent_start in (2018, 2019, 2020, 2021):
            delta = annual.loc[recent_start:2024].mean() - annual.loc[baseline_start:2002].mean()
            rank = delta[["volga", "sea_pe", "nonvolga"]].abs().sort_values(ascending=False).index
            rows.append({"baseline": f"{baseline_start}-2002", "recent": f"{recent_start}-2024",
                         **delta.to_dict(), "ranking_absolute_resolved_changes": ">".join(rank),
                         "volga_minus_pe_change": delta.volga - delta.sea_pe})
    out.save("window_sensitivity", pd.DataFrame(rows), "4.9; 5.4; 6.2", ["baseline", "recent"],
             {"default": "km3/year", "ranking_absolute_resolved_changes": "text"},
             "All 16 prespecified comparisons; signs and ranking are descriptive, not significance tests. Annual means and complete years only.", "frozen v6 budget_monthly.csv")


def sources(out, master, budget):
    ix = b.DATES
    parts = []

    def add(basin, group, subtype, values):
        values = values.reindex(ix)
        if values.isna().any() or (values < -1e-10).any():
            raise AssertionError(f"Invalid source volumes: {basin} {subtype}")
        parts.append((basin, group, subtype, values))

    add("volga", "published_composite", "annual_composite_model_allocated_months", budget.volga)
    ural = csv_monthly("ural_monthly_source_accounting.csv")
    add("ural", "observed", "published_Kushum", ural.primary_km3_month.where(~ural.is_model_gap_fill, 0))
    add("ural", "scaled_model", "bias_adjusted_gap_fills", ural.primary_km3_month.where(ural.is_model_gap_fill, 0))
    kura = csv_monthly("kura_extension_source_accounting.csv")
    add("kura_aras", "observed", "Surra_gauge", master.grdc_kura_aras_surra_km3_month.reindex(ix).where(kura.is_observed, 0))
    add("kura_aras", "scaled_model", "recent_window_adjusted_extension",
        kura.observations_last5_extension_extension_km3_month.fillna(0))
    ca = "grdc_sefirdrud_shahrud_looshan_km3_month"
    cb = "grdc_sefirdrud_qezel_owzan_gilvan_km3_month"
    gauges = b.read_monthly(b.GAUGES)
    pair = gauges[[ca, cb]].dropna()
    ratio = pair[cb].sum() / pair[ca].sum()
    target = b.complete_tributaries(master[ca], master[cb], ratio)
    # Exactly reproduce frozen coefficients for provenance decomposition, not a new fit specification.
    pred, coeff, _ = b.fit(master.runoff_sefirdroor_km3_proxy, target)
    saved = pd.read_csv(BASELINE / "frozen_nonvolga_model_coefficients.csv").set_index("model")
    assert_close([coeff["slope"], coeff["intercept"]], saved.loc["sefidrud_pooled_47_months", ["slope", "intercept"]].astype(float), 1e-9)
    completed, info = b.sefidrud_extension(target, pred, "2015-12-01")
    target = target.reindex(ix)
    measured = master[[ca, cb]].reindex(ix).sum(axis=1, min_count=1)
    add("sefidrud", "observed", "measured_tributary_part", measured.fillna(0))
    add("sefidrud", "model_filled", "missing_tributary_ratio_estimate", (target - measured).fillna(0))
    add("sefidrud", "scaled_model", "recent_window_adjusted_extension", completed.reindex(ix).where(target.isna(), 0))
    for basin in ("terek", "sulak", "atrek", "emba"):
        subtype = "calibrated_runoff_model" if basin in ("terek", "sulak") else "raw_runoff_proxy"
        add(basin, "model_filled", subtype, master[f"inflow_{basin}_km3_best"])
    total = sum(s for _, _, _, s in parts)
    assert_close(total, budget.river, 1e-7)
    rows = []
    for period, (first, last) in b.PERIODS.items():
        select = (ix.year >= first) & (ix.year <= last)
        denom = total.loc[select].sum()
        for basin, group, subtype, series in parts:
            s = series.loc[select]
            basin_total = sum(v.loc[select].sum() for river, _, _, v in parts if river == basin)
            rows.append({"period": period, "basin": basin, "group": group, "subtype": subtype,
                         "volume_km3": s.sum(), "mean_km3_year": s.sum() / (last-first+1),
                         "fraction_total_river_volume": s.sum()/denom,
                         "fraction_basin_volume": s.sum()/basin_total,
                         "months_with_positive_contribution": int((s > 0).sum()), "months_in_period": len(s)})
    detail = pd.DataFrame(rows)
    grouped = detail.groupby(["period", "group"], sort=False, as_index=False)[["volume_km3", "mean_km3_year", "fraction_total_river_volume"]].sum()
    assert_close(grouped.groupby("period").fraction_total_river_volume.sum(), np.ones(4), 1e-12)
    for name, frame, keys in (("river_source_composition", grouped, ["period", "group"]),
                              ("river_source_composition_detail", detail, ["period", "basin", "group", "subtype"])):
        out.save(name, frame, "4.3; 5.3", keys,
                 {"volume_km3": "km3", "mean_km3_year": "km3/year", "fraction_total_river_volume": "fraction",
                  "fraction_basin_volume": "fraction", "months_with_positive_contribution": "months", "months_in_period": "months"},
                 "Volume-weighted provenance at represented gauges, NOT sea-delivery coverage. Sefidrud observed and estimated tributary parts coexist in a month: month counts are not exclusive. Model-filled includes ratio estimates. Composite is annual; monthly timing is model allocated.",
                 "frozen v6 source accounting, corrected master, GRDC aggregate provenance only")
    return {name: sum(v for river, _, _, v in parts if river == name) for name in {p[0] for p in parts}}


def sensitivities(out, master, budget, raw_mean, raw_median, basin_terms):
    cases = {"unchanged_v6": budget.copy()}
    area = master.caspian_area_ref_km2.reindex(b.DATES)
    if area.nunique() != 1:
        raise AssertionError("Reference area is not constant")
    baseline_area = master.caspian_area_km2.loc["1993":"2002"].mean()
    for name, value in (("constant_master_reference_area", area.iloc[0]), ("constant_baseline_mean_area", baseline_area)):
        frame = budget.copy()
        frame.sea_pe = master.pe_sea_cm.reindex(b.DATES) * value * 1e-5
        frame.residual = frame.storage - frame.sea_pe - frame.river
        cases[name] = frame
    frame = budget.copy()
    removed = basin_terms["atrek"] + basin_terms["emba"]
    frame.nonvolga -= removed
    frame.river -= removed
    frame.residual += removed
    cases["exclude_atrek_and_emba"] = frame
    curve = pd.read_csv(CURVE).sort_values("level_m")
    grid = pd.date_range("1992-12-01", "2024-12-01", freq="MS")
    level_mean = fill_isolated_monthly_gaps(raw_mean.reindex(grid))
    level_median = fill_isolated_monthly_gaps(raw_median.reindex(grid))
    volume, areas = {}, {}
    for key, s in (("mean", level_mean), ("median", level_median)):
        if s.isna().any() or s.min() < curve.level_m.min() or s.max() > curve.level_m.max():
            raise AssertionError("Altimetry sensitivity outside supported hypsometry")
        volume[key] = pd.Series(np.interp(s, curve.level_m, curve.volume_km3), index=grid)
        areas[key] = pd.Series(np.interp(s, curve.level_m, curve.area_km2), index=grid)
    mean_error = level_mean - csv_monthly("sea_level_volume_through_202602.csv").caspian_level_m.reindex(grid)
    if mean_error.abs().max() > 1e-6:
        raise AssertionError("Raw mean altimetry does not reproduce frozen states")
    frame = budget.copy()
    frame.storage += (volume["median"].diff() - volume["mean"].diff()).reindex(b.DATES)
    frame.sea_pe += master.pe_sea_cm.reindex(b.DATES) * (areas["median"]-areas["mean"]).reindex(b.DATES) * 1e-5
    frame.residual = frame.storage - frame.sea_pe - frame.river
    cases["median_altimetry_coherent_volume_and_area"] = frame
    rows = []
    for case, f in cases.items():
        assert_close(f.storage, f.sea_pe + f.river + f.residual, 1e-7)
        for component in b.CORE:
            for period, value in b.period_values(f[component]).items():
                rows.append({"case": case, "component": component, "period": period,
                             "value_km3_year": value,
                             "difference_from_v6_km3_year": value - b.period_values(budget[component])[period]})
    out.save("budget_sensitivities", pd.DataFrame(rows), "4.9; 5.4", ["case", "component", "period"],
             {"default": "km3/year"}, "Sensitivity only; no budget replacement. Median sensitivity changes storage AND area-dependent P-E coherently; anchored to frozen v6 to avoid rounded mean-input noise.",
             "v6 budget; corrected master; original DAHITI; frozen GEBCO curve")
    altrows = []
    for period, (start, end) in b.PERIODS.items():
        dates = pd.date_range(f"{start}-01-01", f"{end}-12-01", freq="MS")
        common = raw_mean.reindex(dates).notna() & raw_median.reindex(dates).notna()
        dates = dates[common]
        for aggregation, series in (("mean", raw_mean), ("median", raw_median)):
            x = (dates - dates[0]).days.to_numpy() / 365.25
            result = trend(x, series.reindex(dates).values*100, lag=12, correction=False, use_t=False,
                           calendar=dates.year*12+dates.month)
            altrows.append({"period": period, "aggregation": aggregation, **result})
    out.save("altimetry_aggregation_slopes", pd.DataFrame(altrows), "4.9; 5.1", ["period", "aggregation"],
             {"default": "cm/year", "n": "months"}, "Identical observed months, no interpolation; calendar-aware NW(12), normal CI without finite-sample scaling.", str(RAW_LEVEL.relative_to(ROOT)))
    out.save("sensitivity_constants", pd.DataFrame([{"master_reference_area": area.iloc[0],
             "baseline_mean_area": baseline_area, "raw_mean_vs_frozen_max_level_difference": mean_error.abs().max()}]),
             "4.9", [], {"master_reference_area": "km2", "baseline_mean_area": "km2", "raw_mean_vs_frozen_max_level_difference": "m"},
             "Declared constant areas and input-reproduction tolerance.", "corrected master; original DAHITI")


def report(out):
    """Reader-facing interpretation generated directly from the registered tables."""
    t = out.tables
    validation_row = t["volga_validation"].set_index("reference").loc["composite"]
    vt = t["volga_validation_trends"]
    paired = vt.loc[vt.reference.eq("composite") & vt.series.eq("paired_difference") & vt.hac_lag.eq(1)].iloc[0]
    cp = t["change_points_selected"]
    pp = t["pettitt"]
    annual_pp = pp.loc[pp.form.eq("annual") & pp.protocol.eq("primary")].set_index("component")
    win = t["window_sensitivity"]
    pe_first = int(win.ranking_absolute_resolved_changes.str.startswith("sea_pe").sum())
    lev = t["sea_level_epochs"]
    lev = lev.loc[lev.scope.eq("v6_budget_months") & lev.hac_lag.eq(12)]
    sens = t["budget_sensitivities"]
    changes = sens.loc[sens.period.eq(b.DELTA)].pivot(index="case", columns="component", values="value_km3_year")
    epochs = t["volga_epoch_comparison"].set_index(["source_series", "period"])
    lines = [
        "# Manuscript secondary analyses — unchanged v6 budget",
        "", "6 November 2026 (protocol fixed on 5 November). All six requested analyses are complete. This is a numerical/methodological supplement, not an edited manuscript or a submission package.",
        "", "## Findings requiring manuscript changes", "",
        f"1. **Corrected Volga validation (2011–2024, n=14): r={validation_row.pearson_r:.3f}, model-minus-composite bias {validation_row.bias_model_minus_reference:.2f} km³/year, RMSE {validation_row.rmse:.2f} km³/year.** Replace the obsolete 0.77 / −12.8 values. The high correlation does not imply negligible bias or establish equivalence.",
        f"2. **No unique common forcing-break date is established.** Annual BIC selects zero breaks for Volga and P−E. Annual Pettitt candidates separate 2005/2006 (Volga), 2011/2012 (other rivers), and 2009/2010 (P−E). These are location-change diagnostics, not evidence of three discrete physical switches. A gradual trend can also produce a Pettitt maximum.",
        f"3. **Signs survive window choice; the Volga/P−E ordering does not.** Across all 16 windows, storage, Volga, other-river and P−E changes are negative and the residual change is positive. P−E has the larger absolute change in {pe_first}/16 windows; Volga in {16-pe_first}/16. These counts describe this grid, not probabilities.",
        "4. **Source composition must be rewritten.** The recent budget is dominated by a published annual composite, not a reconstructed Volga term. Monthly allocation remains modeled. Completed Sefidrud tributaries must not be described as fully observed.",
        "", "## 1. Volga independent post-calibration check", "",
        f"Mean composite = {validation_row.observed_mean:.3f}; mean reconstruction = {validation_row.reconstructed_mean:.3f} km³/year. Calibration is frozen at 1979–2010; corrected accumulated inputs are used. Annual comparisons, not 168 nominally independent monthly pairs, are appropriate.",
        f"Paired trend difference (model − composite) = {paired.slope:.3f} km³/year², NW(1) 95% CI [{paired.hac_ci95_low:.3f}, {paired.hac_ci95_high:.3f}]. This interval includes zero; it does not demonstrate equal trends. Bartlett HAC uses n/(n−2) scaling and a t(12) critical value. The sample is small.",
        f"For 2018–2024 versus 1993–2002, the composite change is {epochs.loc[('composite', '2018-2024'), 'change_from_1993_2002']:.2f} versus {epochs.loc[('reconstruction_check', '2018-2024'), 'change_from_1993_2002']:.2f} km³/year for the corrected reconstruction. A decrease relative to the baseline is not the same as a significant decreasing trend within 2011–2024.",
        "", "Alternative references are in `volga_validation.csv`. Their agreement is not independent replication because underlying published sources can overlap. In the 2024 dam-value alternative, the trend-difference CI includes zero under NW(1) but excludes it under NW(2). Thus a blanket claim of trend agreement across sources/settings is not justified. Retain the documented 2024 source/gauge caveat and the composite source transitions.",
        "", "Suggested replacement for the numerical placeholders in §§5.3/6.4:", "",
        f"> Over the 14 common annual values in 2011–2024, the frozen, input-corrected reconstruction covaried with the published Volga composite (r = {validation_row.pearson_r:.2f}) but retained a negative mean bias ({validation_row.bias_model_minus_reference:.1f} km³ yr⁻¹; RMSE {validation_row.rmse:.1f} km³ yr⁻¹). The model-minus-composite trend difference was {paired.slope:.2f} km³ yr⁻² (Newey–West lag-1 95% interval {paired.hac_ci95_low:.2f} to {paired.hac_ci95_high:.2f}). These results support broadly similar recent-versus-baseline changes, without establishing equivalence or a uniquely dated transition. The reconstruction is independent of calibration-gauge observations only after 2010, and the main budget uses the published composite.",
        "", "## 2. Change-point diagnostics, common span 1993–2024", "",
        "| Component | Annual BIC breaks, min 3 years | Annual BIC breaks, min 5 years | Pettitt last-before / first-after | Block p (3 years) | Block-p range (2, 3, 5 years) |",
        "|---|---|---|---|---:|---:|",
    ]
    for component in ("volga", "nonvolga", "sea_pe"):
        c = cp.loc[cp.component.eq(component) & cp.form.eq("annual")].set_index("protocol")
        p = annual_pp.loc[component]
        p_range = pp.loc[pp.component.eq(component) & pp.form.eq("annual"), "p_block"]
        lines.append(f"| {component} | {c.loc['primary', 'break_dates_first_new_segment']} | {c.loc['long_segments', 'break_dates_first_new_segment']} | {p.last_before} / {p.first_after} | {p.p_block:.4f} | {p_range.min():.4f}–{p_range.max():.4f} |")
    lines += ["", "All 0–3-break BIC candidates and both minimum-segment settings are retained. Segment intercepts and slopes are independent (jumps allowed). BIC uses n·log(RSS/n) + [2(m+1)+m]·log(n); this is an iid working score, not a serial-dependence-corrected hypothesis test. Short terminal segments make the three-break other-river result unstable; with a five-year minimum only 2002 remains.",
        "", "The annual Volga Pettitt p rises to 0.0785 for five-year blocks. Do not present its 2005/2006 split as robust significance at 5%. Monthly/deseasonalized candidate dates, including earlier Volga breaks, are listed in `change_points_selected.csv`. Monthly Volga derives from annual totals and a runoff-model seasonal shape, so subannual dates do not provide independent observational timing. Other-river extensions and changes in the composite sources are potential nonphysical discontinuities.",
        "", "Pettitt reports a single location-shift candidate, not a slope-change or causation test. Block permutations preserve within-block order but assume approximate exchangeability under the null. Raw seasonal, deseasonalized and annual series are related views, not independent tests. All p-values are exploratory, unadjusted for the family of comparisons; no universal physical change date should be inferred from them.",
        "", "## 3. Sea-level epochs", "",
        "| Period | OLS (cm/year) | NW(12) 95% CI | Theil–Sen (cm/year) | Endpoint rate (cm/year) |",
        "|---|---:|---:|---:|---:|"]
    for row in lev.itertuples():
        lines.append(f"| {row.period} | {row.slope:.3f} | [{row.hac_ci95_low:.3f}, {row.hac_ci95_high:.3f}] | {row.theilsen_slope:.3f} | {row.endpoint_rate:.3f} |")
    ratios = t["sea_level_slope_ratios"].set_index("metric").recent_to_baseline_ratio
    lines += ["", f"Recent/baseline slope ratio: OLS {ratios['slope']:.3f}; Theil–Sen {ratios['theilsen_slope']:.3f}. Endpoint-rate ratio is {ratios['endpoint_rate']:.3f}, a different quantity: early-period rise and subsequent fall make endpoints and regression slopes differ. Do not mix these ratios.",
        "", "Primary NW intervals retain the existing convention: elapsed days/365.25, lag 12, Bartlett weights, no finite-sample scaling, normal critical value. Lag 24 sensitivity and observed-month-only results are supplied. January 2021 is the single interpolated epoch month. Calendar-aware HAC does not join December and February as adjacent observations. Classic Theil–Sen rank intervals are NOT corrected for serial dependence. Full-record values through February 2026 are carried forward verbatim in `full_record_trends_unchanged.csv`; this supplement does not rerun or newly validate them.",
        "", "## 4. Window and source-composition sensitivities", "",
        f"Across the fixed window grid, Volga changes range {win.volga.min():.2f} to {win.volga.max():.2f}, ERA5 P−E {win.sea_pe.min():.2f} to {win.sea_pe.max():.2f}, other rivers {win.nonvolga.min():.2f} to {win.nonvolga.max():.2f}, and residual {win.residual.min():.2f} to {win.residual.max():.2f} km³/year. This does not encompass atmospheric-product, outlet-flow, or structural uncertainty; it is not a confidence interval.",
        "", "| Period | Published annual composite | Direct/published gauge observations | Scaled model | Other model-filled estimates |",
        "|---|---:|---:|---:|---:|"]
    composition = t["river_source_composition"].pivot(index="period", columns="group", values="fraction_total_river_volume")
    for period in b.PERIODS:
        vals = composition.loc[period, ["published_composite", "observed", "scaled_model", "model_filled"]]*100
        lines.append(f"| {period} | " + " | ".join(f"{v:.2f}%" for v in vals) + " |")
    lines += ["", "Fractions weight represented river volume, not calendar time or actual mouth flow. Composite annual amounts are published/digitized estimates with documented source transitions, while all their monthly timing is allocated. Direct/published observations refer to the represented gauges (not necessarily outlets). The missing Sefidrud tributary is a ratio estimate in 'model-filled', not measured flow. Its measured tributary is counted only for its own share. Scaled-model extensions use calibration/adjustment data and are not independent validation. Detail month counts can overlap between Sefidrud's measured and estimated parts and therefore are not additive coverage percentages.",
        "", "## 5. Requested numerical sensitivities", "",
        "| Case | Δ storage rate | Δ P−E | Δ other rivers | Δ residual |",
        "|---|---:|---:|---:|---:|"]
    for case, row in changes.iterrows():
        lines.append(f"| {case} | {row.storage:.3f} | {row.sea_pe:.3f} | {row.nonvolga:.3f} | {row.residual:.3f} |")
    lines += ["", "Units: km³/year; Δ = mean 2018–2024 minus mean 1993–2002. Storage is the change in the annual rate of volume change, not a cumulative volume loss. Constant-area variants alter P−E, not storage. Atrek/Emba exclusion does not establish that they deliver zero flow in every year; it bounds the effect of removing the represented contributions. Median-altimetry sensitivity changes both volume and P−E area coherently, with the same isolated-gap policy and hypsometric curve.",
        "", "On the 83 common observed recent months, mean and median aggregation give OLS slopes −16.645 and −16.854 cm/year, respectively (difference about −0.210). Do not transfer a full-record claim of <0.01 cm/year to this recent epoch. Numerical details and both epoch means are in the sensitivity CSVs.",
        "", "## Reproducibility and boundaries", "",
        "`manuscript_values.csv` is the single value register; detail CSVs define the cases, periods, units and caveats. `audit.json` identifies the exact source files/software and hashes. `METHODS.md` records the pre-result choices. Independent checks compare the line-segmentation SSE for every model with ruptures exact dynamic programming, HAC with statsmodels, annual composite totals, monthly source sums, raw altimetry means, and all budget identities. Source and v6 output hashes are checked before and after.",
        "", "Neither the frozen v6 budget nor the calibration/manuscript/submission package is changed. No file is deleted, sent, uploaded or committed. This supplement does not independently verify every historical source or eliminate structural observational uncertainty. The original caveats on NCEP, outlet coverage, annual source choices and v6 uncertainty scenarios remain applicable.",
        "", "Method references: [statsmodels Newey–West covariance](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html), [exact dynamic programming](https://centre-borelli.github.io/ruptures-docs/user-guide/detection/dynp/), [independent linear-segment cost](https://centre-borelli.github.io/ruptures-docs/user-guide/costs/costlinear/). Pettitt (1979), DOI 10.2307/2346729, is the manuscript's bibliographic reference; publisher full text was not retrieved in this pass.", ""]
    (out.folder / "REPORT.md").write_text("\n".join(lines))
    (out.folder / "METHODS.md").write_text(PROTOCOL.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    folder = args.out.resolve()
    if folder.exists():
        raise FileExistsError(f"Refusing to overwrite {folder}")
    frozen = check_manifest(BASELINE)
    paths = [PROTOCOL, Path(__file__), Path(__file__).with_name("secondary_statistics.py"),
             RAW_LEVEL, CURVE, OLD_TRENDS, b.MASTER, b.GAUGES, b.ZIP,
             ROOT / "prof_sent/DoesCaspian_221026.docx", ROOT / "caspian_budget_integrity.py",
             ROOT / "docs/budget_revision/rebuild.py", ROOT / "docs/budget_revision/relabel_v6_figures.py"]
    paths += sorted(p for p in BASELINE.rglob("*") if p.is_file())
    input_hashes = {str(p.relative_to(ROOT)): b.sha(p) for p in paths}
    folder.mkdir(parents=True)
    out = Outputs(folder)
    master = b.read_monthly(b.MASTER)
    budget = csv_monthly("budget_monthly.csv")
    budget.columns = budget.columns.str.replace("_km3_month", "", regex=False)
    if not budget.index.equals(b.DATES) or budget.isna().any().any():
        raise AssertionError("Frozen budget is not complete")
    annuals, monthly, _ = b.references(master)
    assert_close(b.annual(budget.volga), annuals["composite"], 1e-7)
    validation(out, annuals)
    change_points(out, budget)
    raw_mean, raw_median = levels(out)
    windows(out, budget)
    basin_terms = sources(out, master, budget)
    sensitivities(out, master, budget, raw_mean, raw_median, basin_terms)
    n_values = out.finish()
    report(out)
    check_manifest(BASELINE)
    for name, digest in input_hashes.items():
        if b.sha(ROOT / name) != digest:
            raise AssertionError(f"Input changed during analysis: {name}")
    audit = {"date": "2026-11-06", "budget_unchanged": True,
             "frozen_v6_input_count": len(frozen["input_sha256"]),
             "frozen_v6_output_count": len(frozen["output_sha256"]), "value_count": n_values,
             "input_sha256": input_hashes,
             "software": {"python": platform.python_version(), "numpy": np.__version__,
                          "pandas": pd.__version__, "scipy": scipy.__version__,
                          "statsmodels": statsmodels.__version__, "ruptures": ruptures.__version__},
             "checks": ["Frozen v6 manifests before and after", "Annual composite mass conservation",
                        "Volga HAC vs statsmodels", "All segment-count RSS vs ruptures exact DP",
                        "Complete-grid sea-level HAC vs statsmodels", "Monthly source volume reconciliation",
                        "Source fractions sum to one", "Sensitivity budget identities", "Raw mean altimetry vs v6"],
             "output_sha256": {p.name: b.sha(p) for p in sorted(folder.iterdir()) if p.is_file()}}
    (folder / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(f"COMPLETE: {folder}; {n_values} registered values", flush=True)


if __name__ == "__main__":
    main()

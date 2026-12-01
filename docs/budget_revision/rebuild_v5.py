"""Versioned Ural observation-first water budget. Leaves v4 entirely untouched.

Run: python -B docs/budget_revision/rebuild_v5.py --out output/budget_revision_20261104_v5
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from docs.budget_revision import rebuild as b
from docs.budget_revision import ural_revision as u

BASELINE = ROOT / "output/budget_revision_20261104_v4"


def verify_v4():
    audit = json.loads((BASELINE / "audit.json").read_text())
    for name, expected in audit["input_sha256"].items():
        if b.sha(ROOT / name) != expected:
            raise ValueError(f"v4 protected input changed: {name}")
    for name, expected in audit["output_sha256"].items():
        if b.sha(BASELINE / name) != expected:
            raise ValueError(f"v4 output changed: {name}")


def input_paths():
    return b.input_paths() + [Path(__file__), ROOT / "docs/budget_revision/ural_revision.py",
            ROOT / "docs/budget_revision/extract_ural.py", ROOT / "docs/budget_revision/ural_sources.py",
            ROOT / "docs/budget_revision/verify_ural_sources.py", ROOT / "docs/budget_revision/PROTOCOL_V5.md",
            BASELINE / "audit.json", BASELINE / "table1_period_budget.csv", BASELINE / "period_changes.csv",
            BASELINE / "table2_uncertainty_components.csv"] + sorted(p for p in u.DATA.rglob("*") if p.is_file())


def uncertainty(primary, vm, nv, rates, storage, grealm, storage_sem, boot_sd, ural, sefid, key, scenarios, master):
    # The unchanged v4 helper addresses its primary Ural entry as kushum_only.
    # This local adapter supplies the NEW observation-first primary under that
    # lookup key, then replaces the v4 model-only wording. No alias is exported.
    adapted = {"kushum_only": ural[u.PRIMARY], **{k: s for k, s in ural.items() if k != u.PRIMARY}}
    table, outlet = b.uncertainty(primary, vm, nv, rates, storage, grealm, storage_sem,
                                 boot_sd, adapted, sefid, key, scenarios, master)
    mask = table.component.eq("Ural model")
    table.loc[mask, "component"] = "Ural observation-led series"
    table.loc[mask, "interpretation"] = (
        "Published Kushum months retained; range covers gap-filling and printed-annual-volume alternatives. "
        "SD changes only six filled months, with published observations fixed. Gauge errors, approximate "
        "source months and downstream delivery are not fully quantified; zero conditional SD is not zero uncertainty.")
    table.loc[table.component.eq("Non-Volga repair models"), "interpretation"] = (
        "Five observation-first Ural choices crossed with 18 unchanged Sefidrud alternatives. "
        "Excludes unquantified gauge errors and incompletely measured downstream reaches.")
    return table, outlet


def render_ural(out, monthly, annual, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": True})
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.5), layout="constrained")
    axes[0].plot(annual.index, annual.frozen_v4_km3, "--", color="#EE7733", label="Frozen v4 model (independent check)")
    axes[0].plot(annual.index, annual[u.PRIMARY], color="#4477AA", lw=1.3, label="v5 observation-first budget term")
    complete = annual.published_monthly_derived_km3.notna()
    axes[0].scatter(annual.index[complete], annual.loc[complete, "published_monthly_derived_km3"],
                    color="#222222", s=18, zorder=4, label="Complete published monthly records")
    for year in annual.index[annual.modeled_months.gt(0)]:
        axes[0].scatter(year, annual.loc[year, u.PRIMARY], marker="s", facecolors="none", edgecolors="#4477AA", s=45, zorder=5)
    axes[0].set(title="(a) Ural at Kushum: published discharge and frozen reconstruction", ylabel="Annual volume (km³)")
    # Keep the 2024 flood peak visible; the upper-right legend obscured it.
    axes[0].legend(fontsize=8, loc="upper center")
    axes[1].plot(paired.index, paired.makhambet_over_kushum, "o-", color="#228833", markersize=3)
    axes[1].axhline(1, color=".5", lw=.8)
    axes[1].set(title="(b) Makhambet / Kushum on complete paired years", ylabel="Annual volume ratio", xlabel="Year")
    axes[1].text(.01, .03, "Not a sea-delivery coefficient; Makhambet is still upstream of the mouth.\nGaps and unresolved 2013 Makhambet erratum are excluded.",
                 transform=axes[1].transAxes, fontsize=8, va="bottom")
    for ax in axes:
        ax.grid(alpha=.15)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "figures/fig_ural_validation.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / "figures/fig_ural_validation.svg", bbox_inches="tight")
    plt.close(fig)


def report(out, table, t2, comparison, scores, info, gauge, supplements, checks):
    score = scores.loc[scores.model.eq("frozen_v4_kushum_only")]
    recent = score.loc[score.period.eq("2018-2024")].iloc[0]
    all_years = score.loc[score.period.eq("1993-2024_complete_pairs")].iloc[0]
    small = t2[["component", "central_km3_year", "range_low_km3_year", "range_high_km3_year",
                "conditional_standard_deviation_km3_year"]]
    text = f"""# Caspian water-budget revision v5: Ural observations

4 November 2026. Main comparison: 2018–2024 minus 1993–2002. Units: km³/year.
This version changes only the Ural term and its directly dependent budgets,
sensitivities and figures. v4, the frozen Volga calibration, and all source files
are preserved. No manuscript, email, shared cloud folder or Git commit is updated.

## Main result and comparison with v4

{b.table_markdown(comparison.loc[comparison.period.eq(b.DELTA)])}

The Volga/atmosphere comparison is unchanged. The new residual is still an
accounting remainder, not a measurement of consumption or a closed physical
attribution. Table 2 ranges are finite scenarios, not confidence intervals.

## Table 1

{b.table_markdown(table.reset_index(names="period"))}

## Table 2: main-contrast uncertainty components

{b.table_markdown(small)}

The Ural range now reflects gap-filling and published-volume choices around
the available gauge record. It is not a quantified total measurement error.
Its conditional bootstrap holds published discharges fixed and perturbs only
six missing months. Zero conditional SD in 2018–2024 therefore does not imply
error-free observations. The original v4 Ural model is reported separately,
not treated as another observation of the river.

## What is observed and what is estimated

- {info['source_months_1993_2024']} of 384 Kushum months have published discharge.
  The six missing months are February–April 1999 and January–March 2007.
- Available monthly means are converted using exact calendar-month lengths
  and retained without scaling. Missing months use the frozen Kushum-only
  model adjusted by preceding-five-complete-year volume ratios. No future
  observations enter those factors. All 84 months in 2018–2024 are published.
- The station series contains provider-approximate and rating-curve estimates;
  it is not a record of direct discharge measurements on every day. Flags and
  original explanatory pages are retained in the source register.
- The asterisk in the multiyear discharge table denotes upstream regulation
  or withdrawal influence (discharge legend p. 49), not naturalized flow or
  automatic rejection. Do not subtract upstream withdrawals from this observed
  discharge again.
- The 1999 multiyear annual total, 6.820 km³, coexists with missing monthly
  measurements in the original yearbook. Its undocumented reconstruction
  provenance is not ignored: it enters only the printed-annual-total sensitivity.
- Printed annual volumes and integrations of rounded monthly means are
  reconciled separately. Discrepancies are not silently attributed entirely
  to rounding or removed from the source record.

## Independent frozen-model validation

{b.table_markdown(score[["period", "n_complete_years", "observed_mean_km3_year", "model_mean_km3_year", "bias_km3_year", "rmse_km3_year", "pearson_r"]])}

Across {int(all_years.n_complete_years)} complete matched 1993–2024 years,
r = {all_years.pearson_r:.3f}, bias = {all_years.bias_km3_year:+.3f}, and
RMSE = {all_years.rmse_km3_year:.3f} km³/year. In 2018–2024 the observed
mean is {recent.observed_mean_km3_year:.3f}, versus
{recent.model_mean_km3_year:.3f} in v4. The good 2022 match is not representative
of every recent year: the 2024 flood volume is materially underestimated.
These are validation scores for the frozen model, not the adjusted gap-fill.

## Gauge-to-sea limitation

{b.table_markdown(gauge[["period", "n_complete_paired_years", "ratio_of_paired_volumes", "mean_annual_ratio", "difference_km3_year"]])}

Kushum and Makhambet are respectively 732 and 145 km upstream of the mouth in
the station registry. This is a comparison of two river sections, not a measured
fraction delivered to the sea. Ratios exceed one in some years. Routing/storage,
lateral exchanges and measurement differences can affect the comparison; no
single cause is established here. Do not apply an automatic 4–13% loss factor.
The 2013 Makhambet record is excluded because the 2014 errata require a full
replacement whose corrected table was not located. This does not affect either
main comparison epoch or the primary Kushum series.

`ural_gauge_location_sensitivity.csv` compares the complete main epochs using
Makhambet instead of Kushum. It is separate from Table 2's selected source/gap
range and does not certify Makhambet as measured sea delivery.

## Remaining uncertainty and supplementary tests

The atmospheric products, coupled area/datum tests, Sefidrud repair choices,
Terek/Sulak allowance, and separate NCEP comparison retain v4 definitions.
The selected range contains 7,560 coherent combinations. Exact component
vectors at each endpoint are exported in `residual_range_witnesses.csv`.

{b.table_markdown(supplements.loc[supplements.period.eq(b.DELTA)])}

Neither a finite range nor a positive central residual establishes unconditional
positivity under all unmeasured flows, source errors or management changes.
The conditional outlet allowance is not a confidence interval. Kara-Bogaz-Gol
remains outside the explicit budget. No JRC or SAEM result is introduced.

## Reproducibility and handoff

- Source PDFs, URLs, dates, checksums, exact source pages, quality flags and
  dual-engine extraction checks are stored under
  `data/validation/ural_kazhydromet_20261104/`.
- `table1_period_budget.csv`, `table2_uncertainty_components.csv`,
  `v4_v5_component_comparison.csv` and `table2_v4_v5_comparison.csv` are the
  primary numerical handoff. Annual and monthly budgets, source/gap variants,
  validation diagnostics and provenance are included.
- Five updated budget figures are in `figures/budget_revision_figures.pdf`.
  `fig_ural_validation.png` and its SVG add the Ural validation/reach comparison.
- The output contains public Kazhydromet values and derived quantities, not
  individual GRDC station observations. Public availability is not a blanket
  redistribution licence; cite Kazhydromet and retain source attribution.
- v4 input/output hashes and frozen calibration are checked before and after
  the run. Nonempty output directories cannot be overwritten.
- All run checks: {all(checks.values())}. Automated tests and repeat-run results
  are documented in the final handoff, not assumed from this flag.

Run: `/opt/miniconda3/envs/ds/bin/python -B docs/budget_revision/rebuild_v5.py --out NEW_EMPTY_FOLDER`
"""
    (out / "REPORT.md").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output/budget_revision_20261104_v5")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}")
    if args.bootstrap < 100:
        raise ValueError("At least 100 bootstrap replicates required")
    verify_v4()
    from docs.era5_land_correction.rebuild_20261025 import verify_frozen
    verify_frozen()
    inputs = {str(p.relative_to(ROOT)): b.sha(p) for p in input_paths()}
    source_manifest = json.loads((u.DATA / "source_manifest.json").read_text())
    for source in source_manifest:
        if b.sha(u.DATA / "sources" / source["filename"]) != source["sha256"]:
            raise ValueError("Public source hash mismatch")
    master = b.read_monthly(b.MASTER)
    va, vm, _ = b.references(master)
    before, controls = b.controls(master, vm)
    print("Pre-repair controls", controls, flush=True)
    gauges = b.read_monthly(b.GAUGES)
    native_errors = b.verify_native_gauges(gauges)
    nv4, key4, steps4, fit_meta, diagnostics, boot_sd, repairs_info, frozen_ural, sefid = b.repairs(master, gauges, args.bootstrap)
    v4 = b.assemble(master, vm["composite"], nv4[key4])
    old_table = pd.read_csv(BASELINE / "table1_period_budget.csv", index_col=0)
    np.testing.assert_allclose(v4.apply(b.period_values).loc[list(b.PERIODS)], old_table, atol=6e-8, rtol=0)
    print("v4 reproduced; building observation-first Ural", flush=True)
    ural, params, scores, umonth, uannual, usd, paired, paired_periods, source_reconcile, ural_info, obs = u.build(master, frozen_ural, args.bootstrap)
    other = master[[f"inflow_{k}_km3_best" for k in b.NONVOLGA if k not in ("ural", "sefirdroor")]].sum(axis=1, min_count=5)
    nv = {f"ural_{uk}__sefid_{sk}": other + us + ss
          for (uk, us), (sk, ss) in itertools.product(ural.items(), sefid.items())}
    key = f"ural_{u.PRIMARY}__sefid_pooled_47_months"
    primary = b.assemble(master, vm["composite"], nv[key])
    t1 = primary.apply(b.period_values)
    t4 = v4.apply(b.period_values)
    comparison = pd.DataFrame([{"period": per, "component": col, "v4_km3_year": t4.loc[per, col],
                                "v5_km3_year": t1.loc[per, col], "v5_minus_v4_km3_year": t1.loc[per, col]-t4.loc[per, col]}
                               for per in t1.index for col in b.CORE])
    rates, fluxes = b.sea_rates(master)
    storage, grealm, storage_sem, alignment = b.storage_cases(master)
    print("Atmosphere/storage retained; enumerating scenarios", flush=True)
    scenarios = b.all_scenarios(vm, nv, rates, storage, grealm)
    boot_sd["ural"] = usd
    unc, outlet = uncertainty(primary, vm, nv, rates, storage, grealm, storage_sem, boot_sd, ural, sefid, key, scenarios, master)
    t2 = unc.loc[unc.period.eq(b.DELTA)].drop(columns="period")
    supplements = b.supplementary_stresses(scenarios, sefid, outlet)
    witnesses = []
    for per in t1.index:
        cases = scenarios.loc[scenarios.period.eq(per)]
        for label, subset in (("selected", cases), ("primary_storage_area", cases.loc[cases.storage_case.eq("primary")])):
            for endpoint, idx in (("minimum", subset.residual.idxmin()), ("maximum", subset.residual.idxmax())):
                witnesses.append({"range": label, "endpoint": endpoint, **scenarios.loc[idx].to_dict()})
    atmosphere = pd.DataFrame([{"period": per, "product": product, "sea_pe_km3_year": pe,
                               "residual_km3_year": t1.loc[per, "storage"]-t1.loc[per, "river"]-pe,
                               "role": "separate mixed-surface diagnostic" if product == "ncep" else "selected comparison"}
                              for product in fluxes for per, pe in b.period_values(fluxes[product]).items()])
    gauge_sensitivity = []
    for per in ("1993-2002", "2018-2024"):
        start, end = b.PERIODS[per]
        vals = obs["makhambet"].loc[str(start):str(end)]
        if len(vals) != 12*(end-start+1) or vals.isna().any():
            raise ValueError("Makhambet main epoch incomplete")
        q = vals.sum()/(end-start+1)
        k = b.period_values(ural[u.PRIMARY])[per]
        gauge_sensitivity.append({"period": per, "kushum_primary_km3_year": k, "makhambet_km3_year": q,
                                  "residual_primary_km3_year": t1.loc[per, "residual"],
                                  "residual_makhambet_km3_year": t1.loc[per, "residual"]+k-q})
    g = pd.DataFrame(gauge_sensitivity).set_index("period")
    g.loc[b.DELTA] = g.loc["2018-2024"]-g.loc["1993-2002"]
    old_u = pd.read_csv(BASELINE / "table2_uncertainty_components.csv").replace({"component": {"Ural model": "Ural observation-led series"}})
    t2compare = old_u.merge(t2, on="component", how="outer", suffixes=("_v4", "_v5"))
    for col in ("storage", "sea_pe", "volga"):
        np.testing.assert_array_equal(primary[col], v4[col])
    for label, (a, z) in b.PERIODS.items():
        np.testing.assert_allclose(primary.apply(b.annual).loc[a:z].mean(), t1.loc[label], atol=1e-10, rtol=0)
    np.testing.assert_allclose(primary.nonvolga-v4.nonvolga,
                               ural[u.PRIMARY]-frozen_ural["kushum_only"].reindex(b.DATES), atol=1e-10, rtol=0)
    np.testing.assert_allclose(primary.residual-v4.residual, -(primary.nonvolga-v4.nonvolga), atol=1e-10, rtol=0)
    check_extraction = json.loads((u.DATA / "extraction_checks.json").read_text())
    checks = {"v4_hashes_preserved": True, "v4_table1_reproduced": True, "pre_repair_controls": True,
              "native_gauge_conversion_verified": True, "frozen_volga_unchanged": True,
              "public_source_hashes_match": True,
              "independent_extraction_matches_current_csv": check_extraction["source_csv_sha256"] == b.sha(u.DATA / "monthly_observations.csv"),
              "source_months_preserved": bool((umonth.loc[~umonth.is_model_gap_fill, "primary_km3_month"] == umonth.loc[~umonth.is_model_gap_fill, "published_km3_month"]).all()),
              "exactly_six_gap_months": int(umonth.is_model_gap_fill.sum()) == 6,
              "all_84_recent_months_published": int(umonth.loc["2018":"2024", "is_model_gap_fill"].sum()) == 0,
              "only_ural_changes_primary_budget": True, "annual_period_reconciliation": True,
              "complete_384_budget_months": len(primary) == 384 and not primary.isna().any().any(),
              "monthly_balance_identity": bool(np.allclose(primary.storage, primary.sea_pe+primary.river+primary.residual)),
              "selected_scenarios_7560": len(scenarios.loc[scenarios.period.eq(b.DELTA)]) == 7560,
              "ncep_opposite_sign_retained": bool(b.period_values(fluxes.ncep)[b.DELTA] > 0)}
    if not all(checks.values()):
        raise AssertionError(checks)
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "reproducibility"
    archive.mkdir()
    for path in [Path(__file__), ROOT / "docs/budget_revision/ural_revision.py", ROOT / "docs/budget_revision/PROTOCOL_V5.md",
                 ROOT / "docs/budget_revision/rebuild.py", ROOT / "docs/budget_revision/PROTOCOL.md",
                 ROOT / "docs/budget_revision/extract_ural.py", ROOT / "docs/budget_revision/ural_sources.py",
                 ROOT / "docs/budget_revision/verify_ural_sources.py"]:
        shutil.copy2(path, archive / path.name)
    def save(frame, name, index=True):
        b.write_csv(frame, out, name, index)
    save(t1.loc[list(b.PERIODS)].rename_axis("period"), "table1_period_budget.csv")
    save(t1.loc[[b.DELTA]].rename_axis("comparison"), "period_changes.csv")
    save(t2, "table2_uncertainty_components.csv", False)
    save(unc, "uncertainty_by_period.csv", False)
    save(comparison, "v4_v5_component_comparison.csv", False)
    save(t2compare, "table2_v4_v5_comparison.csv", False)
    save(primary.rename(columns={c: c+"_km3_month" for c in b.CORE}), "budget_monthly.csv")
    save(primary.apply(b.annual).rename(columns={c: c+"_km3_year" for c in b.CORE}).rename_axis("year"), "budget_annual.csv")
    save(scenarios, "coherent_budget_scenarios.csv", False)
    save(pd.DataFrame(witnesses), "residual_range_witnesses.csv", False)
    save(supplements, "supplementary_structural_sensitivities.csv", False)
    save(b.coupled_area_table(rates, storage), "pe_area_sensitivity.csv", False)
    save(atmosphere, "pe_product_comparison.csv", False)
    save(fluxes.rename(columns={c: c+"_km3_month" for c in fluxes}), "atmospheric_monthly.csv")
    save(pd.DataFrame({k: b.period_values(s) for k, s in nv.items()}).rename_axis("period"), "nonvolga_alternatives.csv")
    save(pd.DataFrame({k: b.period_values(s) for k, s in ural.items()}).rename_axis("period"), "ural_alternative_periods.csv")
    save(pd.DataFrame({k: b.period_values(s) for k, s in sefid.items()}).rename_axis("period"), "sefidrud_alternative_periods.csv")
    save(pd.DataFrame(repairs_info["sefidrud_extension_cases"]), "sefidrud_extension_parameters.csv", False)
    save(fit_meta, "frozen_nonvolga_model_coefficients.csv", False)
    save(params, "ural_gap_parameters.csv", False)
    save(scores, "ural_frozen_model_validation.csv", False)
    save(umonth.rename_axis("date"), "ural_monthly_source_accounting.csv")
    save(uannual.rename_axis("year"), "ural_annual_sources.csv")
    save(paired, "ural_gauge_comparison_annual.csv")
    save(paired_periods, "ural_gauge_comparison_periods.csv", False)
    save(source_reconcile, "ural_source_annual_reconciliation.csv")
    save(g, "ural_gauge_location_sensitivity.csv")
    save(before.apply(b.period_values).rename_axis("period"), "before_repairs_control_budget.csv")
    save(pd.DataFrame(va).rename_axis("year"), "volga_annual_sources.csv")
    save(pd.DataFrame({"composite_allocated_km3_month": vm["composite"],
                       "frozen_reconstruction_km3_month": vm["reconstruction_check"],
                       "allocation_is_observed_monthly_discharge": False}), "volga_monthly_allocation.csv")
    save(master.loc["1992-12":"2026-02", ["caspian_level_m", "caspian_volume_km3", "caspian_area_km2"]], "sea_level_volume_through_202602.csv")
    envelope = b.scenario_annual_envelope(vm, nv, rates, storage)
    save(envelope.rename_axis("year"), "annual_residual_selected_scenario_envelope.csv")
    b.render_figures(out, primary, t1, unc, atmosphere, envelope, vm, master.estimated_nonvolga_inflow_km3, master)
    render_ural(out, umonth, uannual, paired)
    captions = pd.read_csv(out / "figure_captions.csv")
    captions.loc[captions.figure.eq("fig_river_inflow"), "caption"] += " Ural v5 retains published Kushum monthly discharge except six explicitly model-filled months."
    captions = pd.concat([captions, pd.DataFrame([{"figure": "fig_ural_validation", "caption": "Published Kushum annual volumes integrated from monthly discharge versus the unchanged v4 model. Open squares mark years with model-filled gaps. Lower panel compares complete paired Makhambet/Kushum annual volumes; this is not a sea-delivery fraction. Unresolved 2013 Makhambet erratum is excluded."}])], ignore_index=True)
    save(captions, "figure_captions.csv", False)
    for relative, expected in inputs.items():
        if b.sha(ROOT / relative) != expected:
            raise AssertionError(f"Input changed during run: {relative}")
    verify_v4()
    verify_frozen()
    checks["all_input_hashes_unchanged"] = True
    (out / "checks.json").write_text(json.dumps(checks, indent=2)+"\n")
    report(out, t1, t2, comparison, scores, ural_info, paired_periods, supplements, checks)
    audit = {"version": "v5", "date": "2026-11-04", "protocol": "docs/budget_revision/PROTOCOL_V5.md",
             "ural": ural_info, "v4_repairs": repairs_info, "outlet_stress": outlet,
             "native_conversion_max_abs_errors": native_errors, "grealm_alignment_cm": alignment,
             "input_sha256": inputs, "output_sha256": {str(p.relative_to(out)): b.sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
             "no_raw_grdc_observations_exported": True, "not_a_complete_observed_mouth_budget": True}
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")
    print(t1.to_string(), flush=True)
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()

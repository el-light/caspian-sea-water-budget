"""Kura extension and sampling uncertainty; immutable v5 baseline.

Run with ds Python: python -B docs/budget_revision/rebuild_v6.py --out NEW_FOLDER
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
from docs.budget_revision import rebuild_v5 as v5
from docs.budget_revision import ural_revision as u
from docs.budget_revision import kura_revision as k
from docs.budget_revision import sampling_uncertainty as sampling

BASELINE = ROOT / "output/budget_revision_20261104_v5"
NEW_FILES = ["rebuild_v6.py", "kura_revision.py", "sampling_uncertainty.py",
             "kura_sources.py", "PROTOCOL_V6.md"]


def verify_baseline():
    v5.verify_v4()
    audit = json.loads((BASELINE / "audit.json").read_text())
    for name, expected in audit["input_sha256"].items():
        if b.sha(ROOT / name) != expected:
            raise ValueError(f"v5 protected input changed: {name}")
    for name, expected in audit["output_sha256"].items():
        if b.sha(BASELINE / name) != expected:
            raise ValueError(f"v5 output changed: {name}")


def input_paths():
    return sorted(set(v5.input_paths()
                      + [ROOT / "docs/budget_revision" / name for name in NEW_FILES]
                      + [p for p in k.DATA.rglob("*") if p.is_file()]
                      + [p for p in BASELINE.rglob("*") if p.is_file()]))


def add_sampling_columns(table, stats):
    result = table.copy()
    mapping = {"Storage": "storage", "Sea P-E": "sea_pe", "Volga": "volga",
               "Non-Volga repair models": "nonvolga", "Ural observation-led series": "ural",
               "Sefidrud model": "sefidrud", "Kura observation-led extension": "kura",
               "Residual selected scenarios": "residual"}
    lookup = stats.set_index("component")
    for column in ("welch_se_km3_year", "hac1_se_km3_year", "hac2_se_km3_year"):
        result[column] = np.nan
        selected = result.period.eq(b.DELTA)
        result.loc[selected, column] = result.loc[selected, "component"].map(mapping).map(lookup[column])
    result["sampling_scope"] = "SE columns: primary annual series only; not total error; see Table 2b"
    return result


def render_extra(out, variants, stats):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    names = {k.PRIMARY: "Last 5 years (primary)", "observations_last7_extension": "Last 7 years",
             "observations_last10_extension": "Last 10 years", "observations_unadjusted_extension": "Unadjusted (v5)"}
    for key, label in names.items():
        series = b.annual(variants[key]).loc[2018:2024]
        axes[0].plot(series.index, series, "o-", ms=3, label=label)
    axes[0].set(title="(a) Kura extension: estimates, not observations", ylabel="Annual volume (km³)", xlabel="Year")
    axes[0].legend(fontsize=8, loc="center", bbox_to_anchor=(2021, 10.05),
                   bbox_transform=axes[0].transData, ncol=2)
    components = ["storage", "sea_pe", "volga", "nonvolga", "residual", "volga_minus_sea_pe"]
    labels = ["Storage", "Sea P−E", "Volga", "Non-Volga", "Residual", "Volga minus P−E"]
    data = stats.set_index("component").loc[components]
    for shift, column, label, color in ((-.12, "welch_se_km3_year", "Welch ±1 SE (independent years)", "#4477AA"),
                                        (.12, "hac1_se_km3_year", "HAC(1) ±1 SE (sensitivity)", "#CC6677")):
        axes[1].errorbar(data.change_km3_year, np.arange(len(data)) + shift, xerr=data[column],
                         fmt="o", markersize=3, capsize=3, color=color, label=label)
    axes[1].set_yticks(range(len(labels)), labels)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color=".5", lw=.8)
    axes[1].set(title="(b) Conditional interannual variability", xlabel="2018–2024 minus 1993–2002 (km³/year)")
    axes[1].legend(fontsize=7.5, loc="lower left")
    axes[1].text(.01, -.19, "Not total uncertainty; structural ranges are in the main figures.\nNo equivalence claim follows from overlapping intervals.",
                 transform=axes[1].transAxes, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.15)
    fig.savefig(out / "figures/fig_kura_sampling.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / "figures/fig_kura_sampling.svg", bbox_inches="tight")
    plt.close(fig)


def write_report(out, t1, comparison, params, diagnostics, stats, supplements, scenarios):
    primary = params.loc[params.variant.eq(k.PRIMARY)].iloc[0]
    delta = t1.loc[b.DELTA]
    extrema = scenarios.loc[scenarios.period.eq(b.DELTA), "residual"]
    table = stats[["component", "change_km3_year", "welch_se_km3_year", "hac1_se_km3_year", "hac2_se_km3_year"]]
    text = f"""# Water-budget revision v6 — Kura and interannual variability

5 November 2026. Main contrast: 2018–2024 minus 1993–2002; km³/year.
v5 is preserved. This supersedes v5 budget numbers, NOT the professor's
unchanged Volga decision. No email, manuscript or send package was modified.

## Result

{b.table_markdown(comparison.loc[comparison.period.eq(b.DELTA)])}

The primary non-Volga change is {delta.nonvolga:+.3f}, and residual change
{delta.residual:+.3f}. The Volga and atmospheric changes do not change.
The Kura extension is an assumption supported by historical bias, not a new
measurement or proof that the actual 2018–2024 decline has this magnitude.

## Table 1

{b.table_markdown(t1.loc[list(b.PERIODS)].reset_index(names="period"))}

## Kura evidence and choices

{b.table_markdown(diagnostics)}

{b.table_markdown(params)}

Surra observations through December 2017 are unchanged. For 2018–2024 the
existing corrected proxy is multiplied by {primary.factor:.6f}, the ratio
of total observed to modelled flow in 2013–2017. Five years is the same
completion rule used for Sefidrud, not a choice optimized against the residual.
Seven-year, ten-year and unadjusted extensions remain explicit alternatives.
The original proxy calibration is not refitted. Historical overlap diagnostics
are not independent validation, because the proxy used those observations.

The source search found public operational Surra reports covering part of 2024,
not an admissible full-year series. EUWI+ station tables stop in 2012. A
published 2011–2020 Kura aggregate (7.91 km³/year) has unresolved gauge
comparability, so it is not spliced into Surra. No new post-2017 observations
enter v6. See the archived source register and `PROTOCOL_V6.md` for URLs,
coverage and non-admission reasons. Unretrieved sources are not called verified.

## Table 2 and Table 2b: different kinds of uncertainty

`table2_uncertainty_components.csv` retains coherent structural ranges and
conditional parameter SDs, adds the Kura extension row and separate primary
sampling-SE columns. `table2b_interannual_sampling.csv` contains:

{b.table_markdown(table)}

Welch values are ONE standard error, not 95% bounds. They assume independent
years in each epoch. The separately labelled Welch-t intervals in the CSV are
conditional on that assumption and approximate normality. Lag-1 correlations
are reported separately in each epoch, not estimated after merging the two
periods. HAC(1) and HAC(2), Bartlett weights and n/(n−1) correction, are computed
within each epoch and then combined. They never join 2002 to 2018 as adjacent
years. With just 10 and 7 years neither provides assured coverage for unknown
long-memory/nonstationary behaviour. HAC is not automatically conservative.

Residual and Volga-minus-P–E SEs use the annual paired combinations and retain
covariance; component errors are NOT combined as if independent. The covariance
matrices are supplied. Finite-period means are descriptive: these SEs measure
conditional year-selection variability, not gauge error or total uncertainty.
The flat recent Kura proxy understates unobserved river variability, which the
conditional calculation cannot recover. Its separate factor-bootstrap SD omits
serial dependence and future forcing/management changes. Do not add any SE to
structural ranges as if all were independent Gaussian errors. Failure to reject
a difference is not proof of equivalence or equal causal contributions.

## Coherent scenarios and remaining limits

There are {len(extrema):,} coherent main-contrast scenarios: four Kura × five
Ural × 18 Sefidrud × three Volga × four atmospheric × seven storage/area choices.
Residual range: {extrema.min():+.3f} to {extrema.max():+.3f}. These are finite
sensitivity choices, not confidence limits. The unadjusted Kura choice retains
all v5 cases; no favourable alternative was removed. Endpoint component vectors
are in `residual_range_witnesses.csv`. The five principal budget figures were
regenerated and an extra Kura/sampling figure added.

{b.table_markdown(supplements.loc[supplements.period.eq(b.DELTA)])}

NCEP remains separate, including its opposite-sign P–E contrast. The conditional
outlet allowance remains separate; unconditional positivity of the residual is
not established. Makhambet/Kushum sensitivity is updated for the new residual,
not promoted to measured sea delivery. Surra and Salyan are different upstream
sections, not interchangeable mouth observations. Unmeasured downstream flows,
the Terek/Sulak outlet gap, incomplete Sefidrud knowledge, and intermittent
Atrek/Emba sea delivery remain limitations. Constant model use for a river does
not validate its trend. No new JRC or SAEM analysis is introduced.

## Reproduction

Run `/opt/miniconda3/envs/ds/bin/python -B docs/budget_revision/rebuild_v6.py --out NEW_EMPTY_FOLDER`.
The runner reproduces v5 Table 1 from source inputs, checks all protected v4/v5
hashes and frozen Volga calibration before and after, and refuses overwrites.
Only the Kura term and dependent river/residual change. Prior outputs and all
source files are preserved. No individual GRDC monthly or annual station record
is redistributed in the shareable output. Checks are in `checks.json`; tests,
repeat-run comparison and visual review are documented in the final handoff.
"""
    (out / "REPORT.md").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output/budget_revision_20261105_v6")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}")
    if args.bootstrap < 100:
        raise ValueError("At least 100 replicates required")
    verify_baseline()
    from docs.era5_land_correction.rebuild_20261025 import verify_frozen
    verify_frozen()
    inputs = {str(p.relative_to(ROOT)): b.sha(p) for p in input_paths()}
    for entry in json.loads((k.DATA / "source_manifest.json").read_text()):
        if entry["status"] == "saved" and b.sha(k.DATA / "sources" / entry["filename"]) != entry["sha256"]:
            raise ValueError("Archived Kura source hash mismatch")
    master, gauges = b.read_monthly(b.MASTER), b.read_monthly(b.GAUGES)
    _, vm, _ = b.references(master)
    _, controls = b.controls(master, vm)
    b.verify_native_gauges(gauges)
    print("Reproducing v5 with frozen inputs", flush=True)
    _, _, _, _, _, boot_sd, _, frozen_ural, sefid = b.repairs(master, gauges, args.bootstrap)
    ural, _, _, _, _, usd, _, _, _, _, _ = u.build(master, frozen_ural, args.bootstrap)
    old_other = master[[f"inflow_{river}_km3_best" for river in b.NONVOLGA if river not in ("ural", "sefirdroor")]].sum(axis=1, min_count=5)
    old = b.assemble(master, vm["composite"], old_other + ural[u.PRIMARY] + sefid["pooled_47_months"])
    old_table = pd.read_csv(BASELINE / "table1_period_budget.csv", index_col=0)
    np.testing.assert_allclose(old.apply(b.period_values).loc[list(b.PERIODS)], old_table, atol=6e-8, rtol=0)
    print("v5 reproduced; Kura extension and sampling analysis", flush=True)
    kura, params, diagnostics, ksd, accounting = k.build(master, args.bootstrap)
    other = old_other - master.inflow_kura_aras_km3_best
    nv = {f"ural_{uk}__kura_{kk}__sefid_{sk}": other + us + ks + ss
          for (uk, us), (kk, ks), (sk, ss) in itertools.product(ural.items(), kura.items(), sefid.items())}
    key = f"ural_{u.PRIMARY}__kura_{k.PRIMARY}__sefid_pooled_47_months"
    primary = b.assemble(master, vm["composite"], nv[key])
    t1, t5 = primary.apply(b.period_values), old.apply(b.period_values)
    stats, covariance = sampling.build(primary, kura[k.PRIMARY], ural[u.PRIMARY], sefid["pooled_47_months"])
    comparison = pd.DataFrame([{"period": per, "component": col, "v5_km3_year": t5.loc[per, col],
                                "v6_km3_year": t1.loc[per, col], "v6_minus_v5_km3_year": t1.loc[per, col] - t5.loc[per, col]}
                               for per in t1.index for col in b.CORE])
    rates, fluxes = b.sea_rates(master)
    storage, grealm, storage_sem, _ = b.storage_cases(master)
    scenarios = b.all_scenarios(vm, nv, rates, storage, grealm)
    boot_sd["ural"] = usd
    unc, outlet = v5.uncertainty(primary, vm, nv, rates, storage, grealm, storage_sem,
                                boot_sd, ural, sefid, key, scenarios, master)
    unc.loc[unc.component.eq("Non-Volga repair models"), "interpretation"] = (
        "Five Ural x 18 Sefidrud x four Kura choices; excludes unmeasured reaches and unknown future model error. Not CI.")
    kp = pd.DataFrame({name: b.period_values(series) for name, series in kura.items()})
    extra = pd.DataFrame([{"period": per, "component": "Kura observation-led extension",
                           "central_km3_year": kp.loc[per, k.PRIMARY], "range_low_km3_year": kp.loc[per].min(),
                           "range_high_km3_year": kp.loc[per].max(), "conditional_standard_deviation_km3_year": ksd[per],
                           "range_type": "extension-window scenarios, not CI",
                           "interpretation": "Surra retained to 2017; scaled proxy afterwards. SD resamples five paired years with fixed proxy; excludes dependence and future management/forcing error."}
                          for per in t1.index])
    unc = add_sampling_columns(pd.concat([unc, extra], ignore_index=True), stats)
    supplements = b.supplementary_stresses(scenarios, sefid, outlet)
    witnesses = []
    for per in t1.index:
        cases = scenarios.loc[scenarios.period.eq(per)]
        for name, selected in (("selected", cases), ("primary_storage_area", cases.loc[cases.storage_case.eq("primary")])):
            for endpoint, ix in (("minimum", selected.residual.idxmin()), ("maximum", selected.residual.idxmax())):
                witnesses.append({"range": name, "endpoint": endpoint, **scenarios.loc[ix].to_dict()})
    atmosphere = pd.DataFrame([{"period": per, "product": product, "sea_pe_km3_year": value,
                               "residual_km3_year": t1.loc[per, "storage"] - t1.loc[per, "river"] - value,
                               "role": "separate mixed-surface diagnostic" if product == "ncep" else "selected comparison"}
                              for product in fluxes for per, value in b.period_values(fluxes[product]).items()])
    gauge = pd.read_csv(BASELINE / "ural_gauge_location_sensitivity.csv", index_col=0)
    for col in ("residual_primary_km3_year", "residual_makhambet_km3_year"):
        gauge[col] += (t1.residual - t5.residual).reindex(gauge.index)
    for col in ("storage", "sea_pe", "volga"):
        np.testing.assert_array_equal(primary[col], old[col])
    changed = kura[k.PRIMARY] - master.inflow_kura_aras_km3_best.reindex(b.DATES)
    np.testing.assert_allclose(primary.nonvolga - old.nonvolga, changed, atol=1e-10, rtol=0)
    np.testing.assert_allclose(primary.residual - old.residual, -changed, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(kura[k.PRIMARY].loc[:"2017"], master.grdc_kura_aras_surra_km3_month.reindex(b.DATES).loc[:"2017"])
    for per, (a, z) in b.PERIODS.items():
        np.testing.assert_allclose(primary.apply(b.annual).loc[a:z].mean(), t1.loc[per], atol=1e-10, rtol=0)
    np.testing.assert_allclose(stats.set_index("component").change_km3_year.reindex(b.CORE), t1.loc[b.DELTA], atol=1e-10, rtol=0)
    checks = {"v4_v5_hashes_preserved": True, "v5_table1_reproduced": True, "frozen_volga_preserved": True,
              "pre_repair_controls": True, "surra_observations_preserved": True, "only_kura_changes_budget": True,
              "annual_period_sampling_reconciliation": True, "new_post2017_observations_not_claimed": True,
              "source_hashes_verified": True, "complete_384_months": len(primary) == 384 and not primary.isna().any().any(),
              "budget_identity": bool(np.allclose(primary.storage, primary.sea_pe + primary.river + primary.residual)),
              "selected_scenarios_30240": int(scenarios.period.eq(b.DELTA).sum()) == 30240}
    if not all(checks.values()):
        raise AssertionError(checks)
    out.mkdir(parents=True)
    archive = out / "reproducibility"
    shutil.copytree(BASELINE / "reproducibility", archive)
    for name in NEW_FILES:
        shutil.copy2(ROOT / "docs/budget_revision" / name, archive / name)
    def save(frame, name, index=True):
        b.write_csv(frame, out, name, index)
    save(t1.loc[list(b.PERIODS)].rename_axis("period"), "table1_period_budget.csv")
    save(t1.loc[[b.DELTA]].rename_axis("comparison"), "period_changes.csv")
    save(unc.loc[unc.period.eq(b.DELTA)].drop(columns="period"), "table2_uncertainty_components.csv", False)
    save(unc, "uncertainty_by_period.csv", False)
    save(stats, "table2b_interannual_sampling.csv", False)
    save(covariance, "sampling_covariance.csv", False)
    save(comparison, "v5_v6_component_comparison.csv", False)
    save(primary.rename(columns={c: c + "_km3_month" for c in b.CORE}), "budget_monthly.csv")
    save(primary.apply(b.annual).rename(columns={c: c + "_km3_year" for c in b.CORE}).rename_axis("year"), "budget_annual.csv")
    save(scenarios, "coherent_budget_scenarios.csv", False)
    save(pd.DataFrame(witnesses), "residual_range_witnesses.csv", False)
    save(supplements, "supplementary_structural_sensitivities.csv", False)
    save(atmosphere, "pe_product_comparison.csv", False)
    save(pd.DataFrame({name: b.period_values(series) for name, series in nv.items()}).rename_axis("period"), "nonvolga_alternatives.csv")
    save(kp.rename_axis("period"), "kura_alternative_periods.csv")
    save(params, "kura_extension_parameters.csv", False)
    save(diagnostics, "kura_overlap_diagnostics.csv", False)
    save(accounting, "kura_extension_source_accounting.csv")
    save(gauge, "ural_gauge_location_sensitivity.csv")
    # These diagnostics and source series are unchanged; explicit carry-forward.
    carry = ["pe_area_sensitivity.csv", "atmospheric_monthly.csv", "ural_alternative_periods.csv",
             "sefidrud_alternative_periods.csv", "sefidrud_extension_parameters.csv", "frozen_nonvolga_model_coefficients.csv",
             "ural_gap_parameters.csv", "ural_frozen_model_validation.csv", "ural_monthly_source_accounting.csv",
             "ural_annual_sources.csv", "ural_gauge_comparison_annual.csv", "ural_gauge_comparison_periods.csv",
             "ural_source_annual_reconciliation.csv", "before_repairs_control_budget.csv", "volga_annual_sources.csv",
             "volga_monthly_allocation.csv", "sea_level_volume_through_202602.csv"]
    for name in carry:
        shutil.copy2(BASELINE / name, out / name)
    envelope = b.scenario_annual_envelope(vm, nv, rates, storage)
    save(envelope.rename_axis("year"), "annual_residual_selected_scenario_envelope.csv")
    b.render_figures(out, primary, t1, unc, atmosphere, envelope, vm, master.estimated_nonvolga_inflow_km3, master)
    render_extra(out, kura, stats)
    for suffix in ("png", "svg"):
        shutil.copy2(BASELINE / "figures" / f"fig_ural_validation.{suffix}", out / "figures" / f"fig_ural_validation.{suffix}")
    captions = pd.read_csv(out / "figure_captions.csv")
    captions.loc[captions.figure.eq("fig_river_inflow"), "caption"] = (
        "Annual Volga composite, observation-source spread and frozen reconstruction. Non-Volga working estimates include the Ural and Sefidrud repairs and v6 Kura bias-adjusted extension after 2017. Neither line is a fully observed mouth-flow total.")
    captions = pd.concat([captions, pd.DataFrame([
        {"figure": "fig_kura_sampling", "caption": "Kura extension alternatives (not observations) and conditional ±1 SE interannual variability. Independent-year Welch and within-epoch HAC(1) estimates; not total uncertainty or an equivalence test. HAC(2) is supplied in Table 2b."},
        {"figure": "fig_ural_validation", "caption": "Unchanged v5 Ural validation; see PROTOCOL_V5.md. Neither gauge is measured sea delivery."}])], ignore_index=True)
    save(captions, "figure_captions.csv", False)
    verify_baseline()
    verify_frozen()
    for relative, expected in inputs.items():
        if b.sha(ROOT / relative) != expected:
            raise AssertionError(f"Input changed during run: {relative}")
    checks["all_input_hashes_unchanged"] = True
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    write_report(out, t1, comparison, params, diagnostics, stats, supplements, scenarios)
    audit = {"version": "v6", "date": "2026-11-05", "protocol": "docs/budget_revision/PROTOCOL_V6.md",
             "bootstrap_replicates": args.bootstrap, "kura_primary": k.PRIMARY, "pre_repair_controls": controls,
             "input_sha256": inputs, "carried_forward_unchanged": carry,
             "output_sha256": {str(p.relative_to(out)): b.sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
             "no_raw_grdc_observations_exported": True, "not_a_complete_observed_mouth_budget": True}
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(t1.to_string(), flush=True)
    print(stats[["component", "change_km3_year", "welch_se_km3_year", "hac1_se_km3_year"]].to_string(index=False), flush=True)
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()

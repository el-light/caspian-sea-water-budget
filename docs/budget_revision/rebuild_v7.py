"""Calendar-aligned storage (v7); the frozen v6 run is read, never rewritten.

v6 differences volumes at monthly mean levels, so the storage change of month t
runs from mid-month t-1 to mid-month t. v7 estimates the level at 00:00 on the
first day of each month as the mean of the two adjacent monthly levels and
differences the volumes at those boundaries. Rivers, P-E, sea areas and every
non-storage alternative are those of v6. See PROTOCOL_V7.md.

Run with ds Python: python -B docs/budget_revision/rebuild_v7.py --out NEW_FOLDER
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
from docs.budget_revision import rebuild_v6 as v6
from docs.budget_revision import ural_revision as u
from docs.budget_revision import kura_revision as k
from docs.budget_revision import sampling_uncertainty as sampling
from docs.budget_revision import secondary_analyses_v6 as s6
from docs.budget_revision.relabel_v6_figures import check_manifest, publication_labels
from caspian_budget_integrity import fill_isolated_monthly_gaps

V6 = ROOT / "output/budget_revision_20261105_v6"
V6_FIGURES = ROOT / "output/budget_revision_20261105_v6_labels1"
DIAGNOSTIC = ROOT / "output/pe_shelf_phase_diagnostic_20261107"
AUDIT = ROOT / "output/pe_shelf_phase_audit_20261107"
RAW = ROOT / "data/dahiti/dahiti.csv"
CURVE = ROOT / "output/source_layers/gebco_caspian_hypsometry_curve.csv"
SEM = ROOT / "output/methodology/altimetry_dahiti_monthly_sem.csv"
GREALM = ROOT / "output/methodology/altimetry_dahiti_vs_grealm_monthly.csv"
BOUNDARIES = pd.date_range("1993-01-01", "2025-01-01", freq="MS", name="boundary")
INTERPOLATED = pd.Timestamp("2021-01-01")  # the one filled month of the DAHITI record
CASES = {"primary": (0., "gebco"), "datum_-1.0m": (-1., "gebco"), "datum_-0.5m": (-.5, "gebco"),
         "datum_+0.5m": (.5, "gebco"), "datum_+1.0m": (1., "gebco"), "smoothed_hypsometry": (0., "smoothed")}


def boundary_levels(h):
    """Level at the start of each month: mean of the two adjacent monthly levels."""
    edge = ((h.shift(1) + h) / 2).reindex(BOUNDARIES)
    if edge.isna().any():
        raise ValueError("Missing boundary level")
    return edge


def aligned_change(volume):
    """Calendar-month storage change V(B_{t+1}) - V(B_t), indexed by month t."""
    if not volume.index.equals(BOUNDARIES):
        raise ValueError("Volumes must be given at every boundary")
    return pd.Series(volume.values[1:] - volume.values[:-1], index=b.DATES)


def curves():
    """GEBCO and smoothed volume curves, as in rebuild.storage_cases."""
    curve = pd.read_csv(CURVE)
    lv, vol, area = (curve[c].values for c in ("level_m", "volume_km3", "area_km2"))
    bands = np.floor(lv).astype(int)
    a_band = np.array([area[bands == x].mean() for x in np.unique(bands)])
    smooth_a = np.interp(lv, np.unique(bands) + .5, a_band)
    smooth_v = vol[0] + np.r_[0, np.cumsum(.5 * (smooth_a[1:] + smooth_a[:-1]) * np.diff(lv) / 1000)]
    return lv, {"gebco": vol, "smoothed": smooth_v}, area


def volume(h, lv, v):
    if h.min() < lv.min() or h.max() > lv.max():
        raise ValueError("Hypsometry extrapolation not allowed")
    return pd.Series(np.interp(h, lv, v), index=h.index)


def storage_cases(master):
    """The seven v6 storage cases at calendar boundaries; sea areas unchanged."""
    old, old_grealm, _, alignment = b.storage_cases(master)
    if set(old) != set(CASES):
        raise AssertionError("Storage cases differ from v6")
    lv, vol, _ = curves()
    h = master.caspian_level_m.loc["1992-12":"2025-01"]
    if h.isna().any():
        raise ValueError("Missing storage states")
    edge = boundary_levels(h)
    cases = {}
    for name, (offset, curve) in CASES.items():
        # The same volume function on monthly mean levels must give v6 exactly.
        np.testing.assert_allclose(volume(h + offset, lv, vol[curve]).diff().reindex(b.DATES), old[name][0], atol=2e-6, rtol=0)
        cases[name] = (aligned_change(volume(edge + offset, lv, vol[curve])), old[name][1])

    # G-REALM: same product alignment as v6; period ends move from December to 1 January.
    g = b.read_monthly(GREALM).grealm_cm.add(alignment) / 100
    grealm, check = {}, {}
    for label, (a, z) in b.PERIODS.items():
        dec = pd.to_datetime([f"{a - 1}-12-01", f"{z}-12-01"])
        jan = dec + pd.offsets.MonthBegin(1)
        ends = (g.reindex(dec).values + g.reindex(jan).values) / 2
        if np.isnan(ends).any():
            raise ValueError("Missing G-REALM boundary")
        grealm[label] = float(np.diff(np.interp(ends, lv, vol["gebco"]))[0] / (z - a + 1))
        check[label] = float(np.diff(np.interp(g.reindex(dec), lv, vol["gebco"]))[0] / (z - a + 1))
    grealm, check = pd.Series(grealm), pd.Series(check)
    grealm[b.DELTA] = grealm["2018-2024"] - grealm["1993-2002"]
    check[b.DELTA] = check["2018-2024"] - check["1993-2002"]
    np.testing.assert_allclose(check, old_grealm, atol=1e-9, rtol=0)

    # Boundary SEM: half the root-sum-square of the two monthly SEMs (independent months).
    sem = b.read_monthly(SEM).sem_cm
    area = master.caspian_area_km2
    def sigma(boundary):
        months = [boundary - pd.offsets.MonthBegin(1), boundary]
        s, a = sem.reindex(months), area.reindex(months)
        if s.isna().any():
            raise ValueError(f"Missing SEM at {boundary:%Y-%m}")
        return .5 * np.sqrt((s ** 2).sum()) * a.mean() / 1e5
    weights = {label: {pd.Timestamp(f"{a}-01-01"): -1 / (z - a + 1), pd.Timestamp(f"{z + 1}-01-01"): 1 / (z - a + 1)}
               for label, (a, z) in b.PERIODS.items()}
    weights[b.DELTA] = {**weights["2018-2024"], **{t: -w for t, w in weights["1993-2002"].items()}}
    std = pd.Series({label: float(np.sqrt(sum((w * sigma(t)) ** 2 for t, w in ws.items()))) for label, ws in weights.items()})

    boundaries = pd.DataFrame({"level_before_m": h.shift(1).reindex(BOUNDARIES), "level_after_m": h.reindex(BOUNDARIES),
                               "boundary_level_m": edge, "volume_km3": volume(edge, lv, vol["gebco"])})
    boundaries["uses_interpolated_month"] = boundaries.index.isin([INTERPOLATED, INTERPOLATED + pd.offsets.MonthBegin(1)])
    return cases, grealm, std, boundaries


def timing_alternatives(master, v6_storage, lv, vol):
    """Other estimates of the boundary storage, reported outside the scenarios."""
    raw = pd.read_csv(RAW, parse_dates=["datetime"]).set_index("datetime").wse.sort_index()
    if not raw.index.is_unique or raw.isna().any():
        raise ValueError("Invalid DAHITI record")
    h = master.caspian_level_m.loc["1992-12":"2025-01"]
    mean = raw.resample("MS").mean().reindex(h.index)
    if not np.isnan(mean[INTERPOLATED]) or (mean - h).drop(INTERPOLATED).abs().max() > 1e-6:
        raise AssertionError("Monthly DAHITI means do not reproduce the frozen levels")
    # Monthly means placed at their mean observation time; the filled month at its midpoint.
    times = raw.index.to_series().resample("MS").mean().reindex(h.index)
    times[INTERPOLATED] = INTERPOLATED + pd.Timedelta(days=15.5)
    stamps = BOUNDARIES.asi8
    observation = pd.Series(np.interp(stamps, pd.DatetimeIndex(times).asi8, h.values), index=BOUNDARIES)
    bracket = pd.Series(np.interp(stamps, raw.index.asi8, raw.values), index=BOUNDARIES)
    right = np.searchsorted(raw.index.asi8, stamps, side="left")
    gaps = pd.Series((raw.index[right] - raw.index[right - 1]).total_seconds() / 86400, index=BOUNDARIES)
    series = {"v6_monthly_mean_states": v6_storage,
              "observation_date_interpolation": aligned_change(volume(observation, lv, vol)),
              "bracketing_solutions": aligned_change(volume(bracket, lv, vol))}
    levels = pd.DataFrame({"observation_date_level_m": observation, "bracketing_level_m": bracket,
                           "bracketing_gap_days": gaps})
    return series, levels


def sensitivities(budget, master, lv, vol, area_curve):
    """Section 5.5 cases of secondary_analyses_v6, with calendar-aligned storage."""
    cases = {"primary_v7": budget.copy()}
    reference = master.caspian_area_ref_km2.reindex(b.DATES)
    if reference.nunique() != 1:
        raise AssertionError("Reference area is not constant")
    for name, value in (("constant_master_reference_area", reference.iloc[0]),
                        ("constant_baseline_mean_area", master.caspian_area_km2.loc["1993":"2002"].mean())):
        cases[name] = budget.copy()
        cases[name]["sea_pe"] = master.pe_sea_cm.reindex(b.DATES) * value * 1e-5
    removed = sum(master[f"inflow_{river}_km3_best"].reindex(b.DATES) for river in ("atrek", "emba"))
    cases["exclude_atrek_and_emba"] = budget.copy()
    cases["exclude_atrek_and_emba"]["nonvolga"] -= removed
    cases["exclude_atrek_and_emba"]["river"] -= removed
    raw_mean, raw_median = s6.raw_altimetry()
    grid = pd.date_range("1992-12-01", "2025-01-01", freq="MS")
    level = {key: fill_isolated_monthly_gaps(s.reindex(grid)) for key, s in (("mean", raw_mean), ("median", raw_median))}
    if (level["mean"] - master.caspian_level_m.reindex(grid)).abs().max() > 1e-6:
        raise AssertionError("Raw mean altimetry does not reproduce the frozen levels")
    change = {key: aligned_change(volume(boundary_levels(s), lv, vol)) for key, s in level.items()}
    area = {key: pd.Series(np.interp(s, lv, area_curve), index=grid).reindex(b.DATES) for key, s in level.items()}
    median = budget.copy()
    median["storage"] += change["median"] - change["mean"]
    median["sea_pe"] += master.pe_sea_cm.reindex(b.DATES) * (area["median"] - area["mean"]) * 1e-5
    cases["median_altimetry_coherent_volume_and_area"] = median
    rows = []
    for case, frame in cases.items():
        frame["residual"] = frame.storage - frame.sea_pe - frame.river
        for component in b.CORE:
            for period, value in b.period_values(frame[component]).items():
                rows.append({"case": case, "component": component, "period": period, "value_km3_year": value,
                             "difference_from_primary_km3_year": value - b.period_values(budget[component])[period]})
    return pd.DataFrame(rows)


def compare_unchanged(scenarios, unc, stats):
    """Only storage and the residual may differ from v6, and only by the storage change."""
    keys = ["storage_case", "pe_case", "volga_case", "nonvolga_case", "period"]
    old = pd.read_csv(V6 / "coherent_budget_scenarios.csv")
    merged = scenarios.merge(old, on=keys, suffixes=("", "_v6"), validate="one_to_one")
    if len(merged) != len(old) or len(merged) != len(scenarios):
        raise AssertionError("Scenario inventory changed")
    for column in ("sea_pe", "volga", "nonvolga", "river"):
        np.testing.assert_allclose(merged[column], merged[column + "_v6"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(merged.residual - merged.residual_v6, merged.storage - merged.storage_v6, atol=1e-7, rtol=0)
    old_unc = pd.read_csv(V6 / "uncertainty_by_period.csv")
    same = ~old_unc.component.isin(["Storage", "Residual primary storage and area", "Residual selected scenarios"])
    new = unc.set_index(["period", "component"]).loc[old_unc.loc[same].set_index(["period", "component"]).index]
    numbers = ["central_km3_year", "range_low_km3_year", "range_high_km3_year", "conditional_standard_deviation_km3_year"]
    np.testing.assert_allclose(new[numbers].to_numpy(float), old_unc.loc[same, numbers].to_numpy(float), atol=1e-7, rtol=0)
    old_stats = pd.read_csv(V6 / "table2b_interannual_sampling.csv").set_index("component")
    keep = old_stats.index.difference(["storage", "residual"])
    columns = ["change_km3_year", "welch_se_km3_year", "hac1_se_km3_year", "hac2_se_km3_year"]
    np.testing.assert_allclose(stats.set_index("component").loc[keep, columns], old_stats.loc[keep, columns], atol=1e-7, rtol=0)
    return len(merged)


def write_report(out, t1, t6, timing, unc, windows, sens, boundaries):
    d, o = t1.loc[b.DELTA], t6.loc[b.DELTA]
    rows = unc.loc[unc.period.eq(b.DELTA) & unc.component.isin(["Storage", "Residual selected scenarios",
                   "Storage timing alternatives", "Residual storage timing alternatives"])]
    main = timing.loc[timing.period.eq(b.DELTA)]
    flagged = ", ".join(f"{x:%Y-%m-%d}" for x in boundaries.index[boundaries.uses_interpolated_month])
    text = f"""# Water-budget revision v7: calendar-aligned storage

7 November 2026. Main contrast: 2018–2024 minus 1993–2002; km³/year. Protocol:
`docs/budget_revision/PROTOCOL_V7.md`. v6 is preserved. No manuscript, email or
send package was modified by this run.

## What changed

Only the storage term. The level at 00:00 on the first day of each month is the
mean of the two adjacent DAHITI monthly levels; the monthly storage change is the
volume difference between consecutive boundaries, so period rates telescope to
1 January levels instead of December monthly means. These boundary levels are
estimates, not observations. The boundaries {flagged} use the interpolated
January 2021 level. Sea areas for P–E remain at the monthly mean level. Rivers,
P–E products, Volga sources and all non-Volga alternatives are those of v6.

| Term | v6 | v7 | v7 − v6 |
|---|---:|---:|---:|
""" + "\n".join(f"| {c} | {o[c]:+.3f} | {d[c]:+.3f} | {d[c] - o[c]:+.3f} |" for c in b.CORE) + f"""

## Table 1

{b.table_markdown(t1.loc[list(b.PERIODS)].reset_index(names="period"))}

## Storage and residual rows of Table 2

{b.table_markdown(rows[["component", "central_km3_year", "range_low_km3_year", "range_high_km3_year", "conditional_standard_deviation_km3_year", "welch_se_km3_year"]])}

## Storage timing alternatives (outside the 30,240 scenarios)

{b.table_markdown(main[["method", "storage_km3_year", "residual_km3_year", "storage_welch_se_km3_year", "residual_welch_se_km3_year"]])}

The bracketing estimate interpolates between the two dated DAHITI solutions
around each boundary and retains short-term scatter that monthly averaging
removes; none of these estimates is an observed boundary storage. The method
was not chosen by how well it closes the budget.

## Windows and sensitivities

Across the 16 windows the residual change ranges from {windows.residual.min():+.2f} to
{windows.residual.max():+.2f} and the storage change from {windows.storage.min():+.2f} to {windows.storage.max():+.2f}.

{b.table_markdown(sens.loc[sens.period.eq(b.DELTA) & sens.component.isin(["storage", "sea_pe", "nonvolga", "residual"])])}

## Reproduction

`/opt/miniconda3/envs/ds/bin/python -B docs/budget_revision/rebuild_v7.py --out NEW_EMPTY_FOLDER`.
The runner first rebuilds the v6 monthly budget from source inputs and requires it
to equal the frozen v6 output; it checks the v6 manifests before and after and
refuses to overwrite. Checks are listed in `checks.json`.
"""
    (out / "REPORT.md").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    frozen = check_manifest(V6)
    check_manifest(V6_FIGURES)
    if args.bootstrap != frozen["bootstrap_replicates"]:
        raise ValueError("Use the v6 bootstrap size so the conditional SDs are comparable")
    from docs.era5_land_correction.rebuild_20261025 import verify_frozen
    verify_frozen()
    paths = v6.input_paths() + [Path(__file__), Path(__file__).with_name("PROTOCOL_V7.md"),
                                Path(v6.__file__), Path(s6.__file__), Path(__file__).with_name("relabel_v6_figures.py"),
                                RAW, CURVE, SEM, GREALM, DIAGNOSTIC / "period_values.csv", AUDIT / "period_results.json"]
    paths += [p for p in V6.rglob("*") if p.is_file()] + [V6_FIGURES / f"figures/fig_ural_validation.{x}" for x in ("png", "svg")]
    inputs = {str(p.relative_to(ROOT)): b.sha(p) for p in sorted(set(paths))}

    print("Rebuilding the v6 budget from source inputs", flush=True)
    master, gauges = b.read_monthly(b.MASTER), b.read_monthly(b.GAUGES)
    _, vm, _ = b.references(master)
    b.verify_native_gauges(gauges)
    _, _, _, _, _, boot_sd, _, frozen_ural, sefid = b.repairs(master, gauges, args.bootstrap)
    ural, _, _, _, _, usd, _, _, _, _, _ = u.build(master, frozen_ural, args.bootstrap)
    kura, params, diagnostics, ksd, accounting = k.build(master, args.bootstrap)
    old_other = master[[f"inflow_{river}_km3_best" for river in b.NONVOLGA if river not in ("ural", "sefirdroor")]].sum(axis=1, min_count=5)
    other = old_other - master.inflow_kura_aras_km3_best
    nv = {f"ural_{uk}__kura_{kk}__sefid_{sk}": other + us + ks + ss
          for (uk, us), (kk, ks), (sk, ss) in itertools.product(ural.items(), kura.items(), sefid.items())}
    key = f"ural_{u.PRIMARY}__kura_{k.PRIMARY}__sefid_pooled_47_months"
    budget6 = b.assemble(master, vm["composite"], nv[key])
    frozen_budget = b.read_monthly(V6 / "budget_monthly.csv").rename(columns=lambda c: c.replace("_km3_month", ""))
    np.testing.assert_allclose(budget6[b.CORE], frozen_budget[b.CORE], atol=1e-7, rtol=0)
    t6 = budget6.apply(b.period_values)
    np.testing.assert_allclose(t6.loc[list(b.PERIODS)], pd.read_csv(V6 / "table1_period_budget.csv", index_col=0), atol=1e-7, rtol=0)

    print("v6 reproduced; calendar-aligned storage", flush=True)
    storage, grealm, storage_sem, boundaries = storage_cases(master)
    primary = budget6.copy()
    primary["storage"] = storage["primary"][0]
    primary["residual"] = primary.storage - primary.sea_pe - primary.river
    np.testing.assert_allclose(primary.storage, primary.sea_pe + primary.river + primary.residual, atol=1e-10, rtol=0)
    t1 = primary.apply(b.period_values)
    for per, (a, z) in b.PERIODS.items():
        # Telescoping: each period rate is the difference of its two 1 January volumes.
        ends = boundaries.volume_km3.loc[[pd.Timestamp(f"{a}-01-01"), pd.Timestamp(f"{z + 1}-01-01")]]
        np.testing.assert_allclose(t1.loc[per, "storage"], np.diff(ends)[0] / (z - a + 1), atol=1e-9, rtol=0)
    earlier = pd.read_csv(DIAGNOSTIC / "period_values.csv", index_col=0).loc[b.DELTA, "storage_end_of_month_km3_year"]
    audited = json.loads((AUDIT / "period_results.json").read_text())
    np.testing.assert_allclose([t1.loc[b.DELTA, "storage"]] * 2, [earlier, audited["storage_adjacent_month_mean_level"]["change"]], atol=1e-6, rtol=0)
    np.testing.assert_allclose(t1.loc[b.DELTA, "residual"], audited["residual_adjacent_month_mean_level"]["change"], atol=1e-6, rtol=0)
    for per in b.PERIODS:
        np.testing.assert_allclose(t1.loc[per, "storage"], audited["storage_adjacent_month_mean_level"][per], atol=1e-6, rtol=0)

    lv, vol, area_curve = curves()
    alternatives, alternative_levels = timing_alternatives(master, budget6.storage, lv, vol["gebco"])
    timing_rows = []
    for method, ds in {"adjacent_monthly_means_primary": primary.storage, **alternatives}.items():
        frame = pd.DataFrame({"storage": ds, "residual": ds - primary.sea_pe - primary.river})
        se = sampling.summarize(frame.apply(b.annual))[0].set_index("component").welch_se_km3_year
        for per, values in frame.apply(b.period_values).iterrows():
            timing_rows.append({"method": method, "period": per, "storage_km3_year": values.storage,
                                "residual_km3_year": values.residual,
                                "storage_welch_se_km3_year": se["storage"] if per == b.DELTA else np.nan,
                                "residual_welch_se_km3_year": se["residual"] if per == b.DELTA else np.nan})
    timing = pd.DataFrame(timing_rows)
    contrast = timing.loc[timing.period.eq(b.DELTA)].set_index("method")[["storage_km3_year", "residual_km3_year"]]
    np.testing.assert_allclose(contrast.loc["v6_monthly_mean_states", ["storage_km3_year", "residual_km3_year"]], t6.loc[b.DELTA, ["storage", "residual"]], atol=1e-9, rtol=0)
    for method, name in (("observation_date_interpolation", "mean_observation_time_linear"), ("bracketing_solutions", "raw_observations_linear")):
        np.testing.assert_allclose(contrast.loc[method, ["storage_km3_year", "residual_km3_year"]],
                                   [audited[f"storage_{name}"]["change"], audited[f"residual_{name}"]["change"]], atol=1e-6, rtol=0)

    print("Scenarios, uncertainty and sampling", flush=True)
    stats, covariance = sampling.build(primary, kura[k.PRIMARY], ural[u.PRIMARY], sefid["pooled_47_months"])
    comparison = pd.DataFrame([{"period": per, "component": col, "v6_km3_year": t6.loc[per, col],
                                "v7_km3_year": t1.loc[per, col], "v7_minus_v6_km3_year": t1.loc[per, col] - t6.loc[per, col]}
                               for per in t1.index for col in b.CORE])
    rates, fluxes = b.sea_rates(master)
    scenarios = b.all_scenarios(vm, nv, rates, storage, grealm)
    boot_sd["ural"] = usd
    unc, outlet = v5.uncertainty(primary, vm, nv, rates, storage, grealm, storage_sem,
                                boot_sd, ural, sefid, key, scenarios, master)
    unc.loc[unc.component.eq("Non-Volga repair models"), "interpretation"] = (
        "Five Ural x 18 Sefidrud x four Kura choices; excludes unmeasured reaches and unknown future model error. Not CI.")
    unc.loc[unc.component.eq("Storage"), "interpretation"] = (
        "Range: datum, hypsometry, G-REALM, all at estimated 1 January boundary levels. SD: boundary-level SEM propagation only; independent endpoint errors assumed.")
    kp = pd.DataFrame({name: b.period_values(series) for name, series in kura.items()})
    extra = [{"period": per, "component": "Kura observation-led extension",
              "central_km3_year": kp.loc[per, k.PRIMARY], "range_low_km3_year": kp.loc[per].min(),
              "range_high_km3_year": kp.loc[per].max(), "conditional_standard_deviation_km3_year": ksd[per],
              "range_type": "extension-window scenarios, not CI",
              "interpretation": "Surra retained to 2017; scaled proxy afterwards. SD resamples five paired years with fixed proxy; excludes dependence and future management/forcing error."}
             for per in t1.index]
    by_period = timing.set_index(["period", "method"])
    for per in t1.index:
        for component, column in (("Storage timing alternatives", "storage_km3_year"), ("Residual storage timing alternatives", "residual_km3_year")):
            values = by_period.loc[per, column]
            extra.append({"period": per, "component": component, "central_km3_year": values["adjacent_monthly_means_primary"],
                          "range_low_km3_year": values.min(), "range_high_km3_year": values.max(),
                          "conditional_standard_deviation_km3_year": np.nan,
                          "range_type": "boundary-estimation sensitivity, not CI; outside the selected scenarios",
                          "interpretation": "Primary adjacent monthly means; v6 monthly mean states; observation-date interpolation; bracketing DAHITI solutions. None is an observed boundary state."})
    unc = v6.add_sampling_columns(pd.concat([unc, pd.DataFrame(extra)], ignore_index=True), stats)
    n_scenarios = compare_unchanged(scenarios, unc, stats)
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
    gauge = pd.read_csv(V6 / "ural_gauge_location_sensitivity.csv", index_col=0)
    for col in ("residual_primary_km3_year", "residual_makhambet_km3_year"):
        gauge[col] += (t1.residual - t6.residual).reindex(gauge.index)
    np.testing.assert_allclose(gauge.residual_primary_km3_year, t1.residual.reindex(gauge.index), atol=1e-7, rtol=0)
    budget = primary[b.CORE].copy()
    sens = sensitivities(budget, master, lv, vol["gebco"], area_curve)
    old_sens = pd.read_csv(ROOT / "output/manuscript_secondary_20261106_v6/budget_sensitivities.csv")
    old_sens = old_sens.replace({"case": {"unchanged_v6": "primary_v7"}}).set_index(["case", "component", "period"]).value_km3_year
    shift = sens.set_index(["case", "component", "period"]).value_km3_year - old_sens
    for component in ("sea_pe", "volga", "nonvolga", "river"):
        np.testing.assert_allclose(shift.xs(component, level="component"), 0, atol=1e-7)
    np.testing.assert_allclose(shift.xs("residual", level="component"), shift.xs("storage", level="component"), atol=1e-7)

    checks = {"v6_manifests_unchanged_before": True, "v6_budget_rebuilt_from_sources": True,
              "v6_volume_functions_reproduced_for_all_storage_cases": True, "v6_grealm_endpoints_reproduced": True,
              "period_rates_telescope_to_boundary_volumes": True, "primary_matches_claude_diagnostic_and_codex_audit": True,
              "timing_alternatives_match_codex_audit": True, "v6_convention_alternative_reproduces_v6": True,
              "only_storage_and_residual_differ_from_v6": True, "sensitivity_cases_differ_only_by_storage": True,
              "selected_scenarios_30240": int(scenarios.period.eq(b.DELTA).sum()) == 30240 and n_scenarios == 151200,
              "complete_384_months": len(primary) == 384 and not primary.isna().any().any(),
              "budget_identity": bool(np.allclose(primary.storage, primary.sea_pe + primary.river + primary.residual))}
    if not all(checks.values()):
        raise AssertionError(checks)

    out.mkdir(parents=True)
    def save(frame, name, index=True):
        b.write_csv(frame, out, name, index)
    save(t1.loc[list(b.PERIODS)].rename_axis("period"), "table1_period_budget.csv")
    save(t1.loc[[b.DELTA]].rename_axis("comparison"), "period_changes.csv")
    save(unc.loc[unc.period.eq(b.DELTA)].drop(columns="period"), "table2_uncertainty_components.csv", False)
    save(unc, "uncertainty_by_period.csv", False)
    save(stats, "table2b_interannual_sampling.csv", False)
    save(covariance, "sampling_covariance.csv", False)
    save(comparison, "v6_v7_component_comparison.csv", False)
    save(primary.rename(columns={c: c + "_km3_month" for c in b.CORE}), "budget_monthly.csv")
    save(primary.apply(b.annual).rename(columns={c: c + "_km3_year" for c in b.CORE}).rename_axis("year"), "budget_annual.csv")
    save(scenarios, "coherent_budget_scenarios.csv", False)
    save(pd.DataFrame(witnesses), "residual_range_witnesses.csv", False)
    save(supplements, "supplementary_structural_sensitivities.csv", False)
    save(atmosphere, "pe_product_comparison.csv", False)
    save(gauge, "ural_gauge_location_sensitivity.csv")
    save(timing, "storage_timing_alternatives.csv", False)
    save(boundaries.join(alternative_levels), "storage_boundaries.csv")
    save(pd.DataFrame({name: b.period_values(series) for name, series in nv.items()}).rename_axis("period"), "nonvolga_alternatives.csv")
    save(kp.rename_axis("period"), "kura_alternative_periods.csv")
    save(params, "kura_extension_parameters.csv", False)
    save(diagnostics, "kura_overlap_diagnostics.csv", False)
    save(accounting, "kura_extension_source_accounting.csv")
    save(sens, "budget_sensitivities.csv", False)
    # Unchanged by the storage convention; carried forward byte for byte.
    carry = ["pe_area_sensitivity.csv", "atmospheric_monthly.csv", "ural_alternative_periods.csv",
             "sefidrud_alternative_periods.csv", "sefidrud_extension_parameters.csv", "frozen_nonvolga_model_coefficients.csv",
             "ural_gap_parameters.csv", "ural_frozen_model_validation.csv", "ural_monthly_source_accounting.csv",
             "ural_annual_sources.csv", "ural_gauge_comparison_annual.csv", "ural_gauge_comparison_periods.csv",
             "ural_source_annual_reconciliation.csv", "before_repairs_control_budget.csv", "volga_annual_sources.csv",
             "volga_monthly_allocation.csv", "sea_level_volume_through_202602.csv"]
    for name in carry:
        shutil.copy2(V6 / name, out / name)
    for name in ("kura_alternative_periods.csv", "kura_extension_parameters.csv", "kura_overlap_diagnostics.csv",
                 "kura_extension_source_accounting.csv", "nonvolga_alternatives.csv"):
        if b.sha(out / name) != b.sha(V6 / name):
            raise AssertionError(f"River output changed: {name}")

    secondary = s6.Outputs(out / "secondary")
    (out / "secondary").mkdir()
    s6.windows(secondary, budget)
    secondary.finish()
    windows = pd.read_csv(out / "secondary/window_sensitivity.csv")
    old_windows = pd.read_csv(ROOT / "output/manuscript_secondary_20261106_v6/window_sensitivity.csv")
    np.testing.assert_allclose(windows[["sea_pe", "volga", "nonvolga", "river"]], old_windows[["sea_pe", "volga", "nonvolga", "river"]], atol=1e-7, rtol=0)
    np.testing.assert_allclose(windows.residual - old_windows.residual, windows.storage - old_windows.storage, atol=1e-7, rtol=0)

    envelope = b.scenario_annual_envelope(vm, nv, rates, storage)
    save(envelope.rename_axis("year"), "annual_residual_selected_scenario_envelope.csv")
    with publication_labels():
        b.render_figures(out, primary, t1, unc, atmosphere, envelope, vm, master.estimated_nonvolga_inflow_km3, master)
        v6.render_extra(out, kura, stats)
    for suffix in ("png", "svg"):
        shutil.copy2(V6_FIGURES / "figures" / f"fig_ural_validation.{suffix}", out / "figures" / f"fig_ural_validation.{suffix}")
    captions = pd.read_csv(out / "figure_captions.csv")
    captions.loc[captions.figure.eq("fig_river_inflow"), "caption"] = (
        "Annual Volga composite, observation-source spread and frozen reconstruction. Non-Volga working estimates include the Ural and Sefidrud repairs and v6 Kura bias-adjusted extension after 2017. Neither line is a fully observed mouth-flow total.")
    captions = pd.concat([captions, pd.DataFrame([
        {"figure": "fig_kura_sampling", "caption": "Kura extension alternatives (not observations) and conditional ±1 SE interannual variability. Independent-year Welch and within-epoch HAC(1) estimates; not total uncertainty or an equivalence test. HAC(2) is supplied in Table 2b."},
        {"figure": "fig_ural_validation", "caption": "Unchanged Ural validation (v6 publication labels). Neither gauge is measured sea delivery."}])], ignore_index=True)
    save(captions, "figure_captions.csv", False)

    write_report(out, t1, t6, timing, unc, windows, sens, boundaries)
    check_manifest(V6)
    check_manifest(V6_FIGURES)
    verify_frozen()
    for relative, expected in inputs.items():
        if b.sha(ROOT / relative) != expected:
            raise AssertionError(f"Input changed during run: {relative}")
    checks["v6_manifests_and_inputs_unchanged_after"] = True
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    audit = {"version": "v7", "date": "2026-11-07", "protocol": "docs/budget_revision/PROTOCOL_V7.md",
             "baseline": str(V6.relative_to(ROOT)), "bootstrap_replicates": args.bootstrap,
             "storage_convention": "1 January boundary level = mean of the two adjacent monthly levels",
             "carried_forward_unchanged": carry, "input_sha256": inputs,
             "output_sha256": {str(p.relative_to(out)): b.sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
             "no_raw_grdc_observations_exported": True, "not_a_complete_observed_mouth_budget": True}
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(comparison.loc[comparison.period.eq(b.DELTA)].to_string(index=False), flush=True)
    print(contrast[["storage_km3_year", "residual_km3_year"]].to_string(), flush=True)
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()

"""Spatial coverage and uncalibrated runoff outside v6 domains; no budget edits.

HydroBASINS reporting region 28 includes disconnected depressions. We separate
these at level 6, and exclude the Kara-Bogaz-Gol drainage from the potential
direct-Caspian runoff estimate. ERA5-Land runoff is generated water on land,
not routed/gauged delivery to the sea. No calibration or delivery factor is fit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point, box
import xarray as xr

from caspian_pipeline_config import BASINS, BALANCE_BASIN_KEYS, PATHS
from docs.budget_revision import rebuild as b
from docs.budget_revision.relabel_v6_figures import BASELINE, check_manifest
from docs.era5_land_correction import rebuild_20261025 as correction

DATA = ROOT / "data/validation/caspian_domain_coverage_20261107"
KBG_MAIN_BAS = 2060066490
REGIONS = {
    "southern_iran": (2811, 2812, 2849),
    "talysh_western_coast": (2847,),
    "northwestern_coast": (2841, 2842, 2843),
    "eastern_coast": (2815, 2816, 2817, 2819, 2821, 2822, 2823),
}
LABELS = {"southern_iran": "Southern Iran (incl. Gorgan and Haraz/Talar coastal region)",
          "talysh_western_coast": "Talysh / western coast (transboundary coastal aggregate)",
          "northwestern_coast": "Northwestern coast (incl. Kuma and adjacent drainage)",
          "eastern_coast": "Eastern coast (potential drainage, often dry)",
          "all_potential_coastal": "All omitted potential coastal drainage"}


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def area_km2(geometry):
    return float(gpd.GeoSeries([geometry], crs=4326).to_crs(6933).area.iloc[0] / 1e6)


def load_geography():
    level4 = gpd.read_file(f"zip://{DATA / 'hybas_eu_lev04_v1c.zip'}")
    level6 = gpd.read_file(f"zip://{DATA / 'hybas_eu_lev06_v1c.zip'}")
    level2 = gpd.read_file(f"zip://{DATA / 'hybas_eu_lev02_v1c.zip'}")
    level4 = level4.loc[level4.PFAF_ID.astype(str).str.startswith("28")].copy()
    level6 = level6.loc[level6.PFAF_ID.astype(str).str.startswith("28")].copy()
    level2 = level2.loc[level2.PFAF_ID.eq(28)]
    if len(level2) != 1 or len(level4) != 39 or len(level6) != 431:
        raise AssertionError("Unexpected source hierarchy")
    sea = gpd.read_file(PATHS["caspian_polygon"]).to_crs(4326).geometry.union_all()
    codes, domain_geometries, domain_rows = set(), [], []
    for basin in BASINS:
        if basin.key not in BALANCE_BASIN_KEYS:
            continue
        layer = gpd.read_file(basin.path).to_crs(4326)
        layer_codes = set(layer.PFAF_ID.astype(int))
        codes.update(layer_codes)
        actual = layer.geometry.union_all()
        downloaded = level4.loc[level4.PFAF_ID.isin(layer_codes)].geometry.union_all()
        mismatch = area_km2(actual.symmetric_difference(downloaded))
        if mismatch > 0.1:
            raise AssertionError(f"Existing domain differs from published source: {basin.key}, {mismatch}")
        domain_geometries.append(actual)
        domain_rows.append({"domain": basin.key, "source_codes": sorted(layer_codes),
                            "area_epsg6933_km2": area_km2(actual),
                            "source_sub_area_km2": float(layer.SUB_AREA.sum()),
                            "source_geometry_difference_km2": mismatch})
    domain_union = shapely.union_all(domain_geometries)
    level6["parent4"] = level6.PFAF_ID.astype(str).str[:4].astype(int)
    level6["inside_eight_domains"] = level6.parent4.isin(codes)
    level6["kbg_drainage"] = level6.MAIN_BAS.eq(KBG_MAIN_BAS)
    level6["category"] = np.select(
        [level6.inside_eight_domains, level6.kbg_drainage, level6.ENDO.ne(0)],
        ["inside_eight_domains", "outside_kbg", "outside_disconnected"],
        default="outside_potential_coastal")
    potential = level6.loc[level6.category.eq("outside_potential_coastal")].copy()
    allowed = {p for parents in REGIONS.values() for p in parents}
    if set(potential.parent4) != allowed:
        raise AssertionError("Unclassified omitted coastal unit")
    # Disjoint categories; subtract the same fixed sea domain used by v6.
    regional = {}
    for key, parents in REGIONS.items():
        regional[key] = potential.loc[potential.parent4.isin(parents)].geometry.union_all().difference(sea)
    regional["all_potential_coastal"] = shapely.union_all(list(regional.values()))
    sum_area = sum(area_km2(regional[key]) for key in REGIONS)
    if abs(sum_area - area_km2(regional["all_potential_coastal"])) > 0.01:
        raise AssertionError("Regional double counting")
    if area_km2(regional["all_potential_coastal"].intersection(domain_union)) > 0.1:
        raise AssertionError("Omitted region overlaps existing domain")
    categories = []
    for category, part in level6.groupby("category"):
        geometry = part.geometry.union_all()
        categories.append({"category": category, "n_level6_units": len(part),
                           "source_sub_area_km2": float(part.SUB_AREA.sum()),
                           "area_epsg6933_km2": area_km2(geometry),
                           "area_excluding_hydrolakes_sea_km2": area_km2(geometry.difference(sea))})
    # The source pour point is at the strait, confirming the KBG sink grouping.
    points = gpd.read_file(f"zip://{DATA / 'hybas_pour_lev06_v1_shp.zip'}")
    outlet = points.loc[points.HYBAS_ID.eq(KBG_MAIN_BAS)].geometry.iloc[0]
    if not box(52.8, 40.9, 53.1, 41.2).contains(outlet):
        raise AssertionError("Unexpected Kara-Bogaz-Gol pour point")
    broad = level2.geometry.iloc[0]
    geometry_info = {
        "reporting_region_pfaf2": 28,
        "reporting_region_source_area_km2": float(level2.SUB_AREA.iloc[0]),
        "reporting_region_area_epsg6933_km2": area_km2(broad),
        "reporting_region_is_not_wholly_surface_connected": True,
        "eight_domain_union_area_epsg6933_km2": area_km2(domain_union),
        "outside_eight_broad_area_epsg6933_km2": area_km2(broad.difference(domain_union)),
        "domain_rows": domain_rows, "partition": categories,
        "within_eight_endo_nonzero_source_area_km2": float(level6.loc[level6.inside_eight_domains & level6.ENDO.ne(0)].SUB_AREA.sum()),
        "kbg_pour_point_lon_lat": [outlet.x, outlet.y],
        "area_method": "EPSG:6933 equal-area geometry; source SUB_AREA is separately retained",
    }
    return regional, potential, level6, domain_union, sea, geometry_info


def fractional_weights(geometry, longitude, latitude):
    """Exact clipped-cell area weights in km², not centre-point inclusion."""
    dx = float(np.median(np.diff(longitude)))
    dy = float(abs(np.median(np.diff(latitude))))
    if not np.allclose(np.diff(longitude), dx) or not np.allclose(abs(np.diff(latitude)), dy):
        raise ValueError("Nonregular grid")
    xx, yy = np.meshgrid(longitude, latitude)
    cells = shapely.box(xx - dx / 2, yy - dy / 2, xx + dx / 2, yy + dy / 2)
    shapely.prepare(geometry)
    touched = shapely.intersects(geometry, cells)
    clipped = shapely.intersection(cells[touched], geometry)
    areas = gpd.GeoSeries(clipped, crs=4326).to_crs(6933).area.to_numpy() / 1e6
    weights = np.zeros(xx.shape)
    weights[touched] = areas
    actual = area_km2(geometry)
    if abs(weights.sum() - actual) / actual > 1e-6:
        raise AssertionError("Grid does not fully cover geographic region")
    return weights, shapely.contains_xy(geometry, xx, yy)


def runoff_analysis(regions):
    original, fixed = correction.FILES["other"]
    if b.sha(fixed) != correction.EXPECTED_FIX["other"]:
        raise AssertionError("Replacement data hash changed")
    dates = pd.date_range("1993-01-01", "2024-12-01", freq="MS")
    bounds = regions["all_potential_coastal"].bounds
    with xr.open_dataset(original) as raw, xr.open_dataset(fixed) as replacement:
        for variable in ("sro", "ssro"):
            if raw[variable].attrs.get("units") != "m" or replacement[variable].attrs.get("units") != "m":
                raise AssertionError("Unexpected runoff units")
        for coordinate in ("latitude", "longitude"):
            np.testing.assert_array_equal(raw[coordinate], replacement[coordinate])
        subset = {"latitude": slice(bounds[3] + 0.1, bounds[1] - 0.1),
                  "longitude": slice(bounds[0] - 0.1, bounds[2] + 0.1)}
        r = raw[["sro", "ssro"]].sel(valid_time=dates, **subset).load()
        f = replacement[["sro", "ssro"]].sel(**subset).load()
        stamps = pd.DatetimeIndex(f.valid_time.values)
        if not ((stamps.hour == 0) & (stamps.day == 2)).all():
            raise AssertionError("Unexpected corrected product timestamp")
        f = f.assign_coords(valid_time=correction.monthly_axis(stamps))
        changes = correction.affected(dates)
        checks = {}
        for var in ("sro", "ssro"):
            controls = f.valid_time.values[~correction.affected(pd.DatetimeIndex(f.valid_time.values))]
            np.testing.assert_array_equal(r[var].sel(valid_time=controls), f[var].sel(valid_time=controls))
            checks[f"{var}_outside_defect_window_exact_match_months"] = len(controls)
        uncorrected = (r.sro.astype("float64") + r.ssro.astype("float64")).values
        corrected = uncorrected.copy()
        corrected[changes] = (f.sro.astype("float64") + f.ssro.astype("float64")).sel(valid_time=dates[changes]).values
        lon, lat = r.longitude.values, r.latitude.values
    finite = np.isfinite(corrected)
    if not np.all(finite == finite[0]):
        raise AssertionError("Time-varying runoff missingness; do not silently change spatial support")
    valid = finite[0]
    minimum = float(np.nanmin(corrected))
    if minimum < -1e-8:
        raise AssertionError(f"Negative generated runoff: {minimum}")
    days = dates.days_in_month.to_numpy()
    values = np.nan_to_num(corrected, nan=0.0) * days[:, None, None] / 1000
    old_values = np.nan_to_num(uncorrected, nan=0.0) * days[:, None, None] / 1000
    xx, yy = np.meshgrid(lon, lat)
    monthly, spatial, weight_arrays = {}, [], {}
    for name, geometry in regions.items():
        weights, centres = fractional_weights(geometry, lon, lat)
        weight_arrays[name] = weights
        total_area = area_km2(geometry)
        supported_area = float(weights[valid].sum())
        if supported_area <= 0:
            raise AssertionError("No finite runoff coverage")
        integral = np.einsum("tij,ij->t", values, weights)
        before = np.einsum("tij,ij->t", old_values, weights)
        # Clearly labelled sensitivity: uniform depth extrapolation to unsupported coastal fractions.
        normalized = integral * total_area / supported_area
        centre_weights = np.cos(np.deg2rad(yy)) * centres * valid
        centre = np.einsum("tij,ij->t", values, centre_weights) / centre_weights.sum() * total_area
        monthly[name] = pd.DataFrame({"finite_grid_integral_km3": integral,
                                      "area_normalized_sensitivity_km3": normalized,
                                      "cell_centre_sensitivity_km3": centre,
                                      "uncorrected_input_diagnostic_km3": before}, index=dates)
        spatial.append({"region": name, "label": LABELS[name], "area_km2": total_area,
                        "area_with_finite_era5land_km2": supported_area,
                        "finite_grid_area_fraction": min(1.0, supported_area / total_area),
                        "clipped_cell_area_partition_error_km2": float(weights.sum() - total_area),
                        "intersected_grid_cells": int((weights > 0).sum()),
                        "finite_intersected_grid_cells": int(((weights > 0) & valid).sum())})
    np.testing.assert_allclose(sum(weight_arrays[k] for k in REGIONS),
                               weight_arrays["all_potential_coastal"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(sum(monthly[k].finite_grid_integral_km3 for k in REGIONS),
                               monthly["all_potential_coastal"].finite_grid_integral_km3,
                               atol=1e-10, rtol=0)
    annual, summary = {}, []
    for name, frame in monthly.items():
        annual[name] = pd.DataFrame({column: b.annual(frame[column]) for column in frame})
        for method in frame:
            periods = b.period_values(frame[method])
            base = annual[name].loc[1993:2002, method]
            recent = annual[name].loc[2018:2024, method]
            summary.append({"region": name, "method": method, "units": "km3/year",
                            **{str(k): float(v) for k, v in periods.items()},
                            "welch_se_of_epoch_change": float(np.sqrt(base.var(ddof=1) / 10 + recent.var(ddof=1) / 7))})
    checks.update({"months": len(dates), "correction_months": int(changes.sum()),
                   "raw_minimum_m_per_day": minimum, "constant_spatial_missingness": True,
                   "integration": "sum((sro+ssro) m/day * actual calendar days * clipped-cell km2 / 1000)",
                   "normalization": "Separate area-normalized sensitivity, not silent replacement of unsupported cells",
                   "delivery_factor_assumed": False,
                   "not_routed_or_calibrated_to_discharge": True})
    return monthly, annual, summary, spatial, checks


def literature_context():
    """Reconcile published post-change contrasts; never substitute epoch means."""
    tables = pd.read_html(DATA / "sharifi_2024_article.html")
    candidates = [t for t in tables if "Discharge change (m3/s)" in t.columns]
    if len(candidates) != 1:
        raise AssertionError("Could not identify Sharifi et al. Table 5")
    table = candidates[0]
    whole = table.loc[table.iloc[:, 0].eq("Whole period of recorded data")].copy()
    whole["change_m3_s"] = whole["Discharge change (m3/s)"].astype(str).str.replace("−", "-", regex=False).astype(float)
    if len(whole) != 11 or whole.loc[whole["River name"].eq("Sefid-Rud"), "change_m3_s"].iloc[0] != -88.86:
        raise AssertionError("Source table changed")
    others = whole.loc[whole["River name"].ne("Sefid-Rud")]
    return {
        "source": "Sharifi et al. (2024), Heliyon 10, e31960; DOI 10.1016/j.heliyon.2024.e31960",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11176795/",
        "source_section_1_1_southern_iran_approx_total_km3_year": 15,
        "source_gauges": 40, "source_data_end_year": 2017,
        "table5_whole_record_rows": whole[["River name", "Gauge name", "Change point", "change_m3_s"]].to_dict(orient="records"),
        "table5_non_sefidrud_sum_m3_s": float(others.change_m3_s.sum()),
        "table5_non_sefidrud_approx_km3_year": float(others.change_m3_s.sum() * 365.25 * 86400 / 1e9),
        "conversion_days_per_year_for_context_only": 365.25,
        "not_a_matched_epoch_contrast": True,
        "limitations": "Selected gauges, different record lengths and break years; no 2018-2024 observations. The 15 km3/year regional statement includes Sefidrud and Atrek. Do not sum the different Table 5 time-window blocks or use their total as missing flow.",
    }


def plot_coverage(out, level6, domain_union, sea, annual):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    colors = {"inside_eight_domains": "#c8d5dc", "outside_disconnected": "#f4e9cc",
              "outside_kbg": "#bd9ad3", "outside_potential_coastal": "#d87643"}
    for category, color in colors.items():
        part = level6.loc[level6.category.eq(category)]
        part.plot(ax=axes[0], color=color, edgecolor="none", label=category)
    gpd.GeoSeries([sea], crs=4326).plot(ax=axes[0], color="#acd9ec", edgecolor="#37718a", linewidth=0.5)
    axes[0].set_xlim(40, 67)
    axes[0].set_ylim(33, 53)
    axes[0].set_title("Geographic coverage (southern / coastal view)")
    axes[0].set_xlabel("Longitude (degrees E)")
    axes[0].set_ylabel("Latitude (degrees N)")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=c, label=l) for c, l in [
        (colors["inside_eight_domains"], "Inside existing domains"),
        (colors["outside_potential_coastal"], "Omitted potential coastal drainage"),
        (colors["outside_disconnected"], "Omitted disconnected depressions"),
        (colors["outside_kbg"], "Kara-Bogaz-Gol drainage (excluded)")]],
        loc="upper right", fontsize=7.5, framealpha=0.95)
    for name in REGIONS:
        series = annual[name].finite_grid_integral_km3
        axes[1].plot(series.index, series, label=name.replace("_", " "), linewidth=1.2)
    total = annual["all_potential_coastal"].finite_grid_integral_km3
    axes[1].plot(total.index, total, color="black", label="Total", linewidth=2)
    axes[1].set_title("ERA5-Land generated runoff, not sea delivery")
    axes[1].set_ylabel("Annual land runoff (km³)")
    axes[1].set_xlabel("Year")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "coverage_diagnostic.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(out)
    check_manifest(BASELINE)
    sources = [Path(__file__), Path(correction.__file__), Path(b.__file__),
               ROOT / "caspian_pipeline_config.py", PATHS["caspian_polygon"], *correction.FILES["other"]]
    sources.extend(DATA.glob("*.zip"))
    sources.append(DATA / "sharifi_2024_article.html")
    sources.append(DATA / "README.md")
    for s in BASINS:
        if s.key in BALANCE_BASIN_KEYS:
            sources.extend(s.path.parent.glob(s.path.stem + ".*"))
    inputs = {str(p.relative_to(ROOT)): b.sha(p) for p in sources}
    regions, potential, level6, domains, sea, geo = load_geography()
    print("Geography classified; integrating corrected ERA5-Land", flush=True)
    monthly, annual, summary, spatial, checks = runoff_analysis(regions)
    out.mkdir(parents=True)
    dump(out / "geographic_accounting.json", geo)
    dump(out / "runoff_summary.json", summary)
    dump(out / "grid_coverage.json", spatial)
    dump(out / "checks.json", checks)
    literature = literature_context()
    dump(out / "literature_context.json", literature)
    unit_rows = level6.drop(columns="geometry").to_dict(orient="records")
    dump(out / "hydrobasins_units.json", unit_rows)
    dump(out / "monthly_generated_runoff.json", {
        k: [{"date": str(i.date()), **{c: float(v) for c, v in r.items()}} for i, r in f.iterrows()]
        for k, f in monthly.items()})
    dump(out / "annual_generated_runoff.json", {
        k: [{"year": int(i), **{c: float(v) for c, v in r.items()}} for i, r in f.iterrows()]
        for k, f in annual.items()})
    gpd.GeoDataFrame({"region": list(regions)}, geometry=list(regions.values()), crs=4326).to_file(
        out / "omitted_coastal_regions.geojson", driver="GeoJSON")
    plot_coverage(out, level6, domains, sea, annual)
    rows = [r for r in summary if r["method"] == "finite_grid_integral_km3"]
    table = "| Region | Area, km² | 1993–2002 | 2018–2024 | Change, km³/yr |\n|---|---:|---:|---:|---:|\n"
    for r in rows:
        area = next(a["area_km2"] for a in spatial if a["region"] == r["region"])
        table += f"| {LABELS[r['region']]} | {area:,.0f} | {r['1993-2002']:.3f} | {r['2018-2024']:.3f} | {r[b.DELTA]:+.3f} |\n"
    geography_table = "\n| Spatial category | Area, km² (equal-area geometry) |\n|---|---:|\n"
    geography_table += f"| Broad HydroBASINS reporting region 28 | {geo['reporting_region_area_epsg6933_km2']:,.0f} |\n"
    geography_table += f"| Union of existing eight domains | {geo['eight_domain_union_area_epsg6933_km2']:,.0f} |\n"
    geography_table += f"| Outside eight domains, broad region | {geo['outside_eight_broad_area_epsg6933_km2']:,.0f} |\n"
    for category in geo["partition"]:
        if category["category"].startswith("outside_"):
            geography_table += f"| {category['category']} (before sea-mask subtraction) | {category['area_epsg6933_km2']:,.0f} |\n"
    report = """# Runoff outside the eight v6 integration domains

7 November 2026. **Diagnostic only: no v6 budget, calibration, uncertainty
ensemble, or manuscript has been changed.**

## Definition and spatial safeguards

The published HydroBASINS Europe level-2 reporting region with PFAF_ID 28 is
the broad regional envelope. It is **not entirely the surface-connected Caspian
catchment**: it includes internally draining areas, including the Lake Urmia
region. Treating its entire area difference as missing Caspian inflow would be
wrong. All existing v6 shapes are checked against their level-4 source units.
At level 6, we separate (a) existing domains, (b) the Kara-Bogaz-Gol main basin,
(c) other ENDO=1/2 units, and (d) omitted potential coastal drainage, ENDO=0.
The KBG sink is MAIN_BAS 2060066490, whose official pour point is at its strait.
Its runoff is not counted as direct inflow to the manuscript's sea domain.

Even ENDO=0 is a topographic/model connectivity classification, **not proof of
perennial river-mouth delivery**. Eastern desert channels and lower-river losses
need particular caution. Group labels identify geographic aggregates, not
individual catchments or national political borders.

EPSG:6933 equal-area geometry gives the reported areas. Original SUB_AREA sums
are retained separately; they use the provider's raster-area convention and
need not be identical. The HydroLAKES sea polygon is excluded from runoff
integration, and the four geographic groups are disjoint and sum to the total.

""" + geography_table + f"""

After excluding the static sea-polygon overlap, omitted potential coastal land
is **{area_km2(regions['all_potential_coastal']):,.0f} km²**. The broader million-km²
difference must not be labelled omitted surface-connected drainage. The level-6
inventory also flags about {geo['within_eight_endo_nonzero_source_area_km2']:,.0f} km²
(provider SUB_AREA convention) of internally draining units **inside** existing
domains. That is another reason why model-domain area is not equivalent to a
gauged, actively contributing river catchment; no existing geometry is changed.

""" + """

## Uncalibrated ERA5-Land runoff

The following is **generated land runoff**, not measured inflow or a corrected
budget. Surface plus subsurface runoff is converted from monthly mean daily
metres using each month's actual day count and integrated with exact clipped
grid-cell areas. September 2022–February 2024 uses the already audited ECMWF
replacement product; all 18 other months in the replacement file match the
original runoff fields exactly. No discharge calibration or delivery ratio is
assumed, no missing grid value is silently treated as measured zero.

The main numerical diagnostic integrates only finite grid support. See
`grid_coverage.json` for the represented fraction of each polygon. Separate
area-normalized and cell-centre-weighting sensitivities are in
`runoff_summary.json`; extrapolating mean depth to missing coastal fractions is
an assumption, not an observation. In this run all intersected cells are finite;
tiny area-sum differences are numerical polygon-splitting effects, not gaps.

""" + table + f"""

## Published hydrological context, not a calibration

[Sharifi et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11176795/)
analyse 40 Iranian coastal gauges with records ending in 2017. Their section
1.1 gives about 15 km³/year for the entire Iranian southern-Caspian region,
including Sefidrud and Atrek. Geography and reference periods do not match this
diagnostic, so it is not a numerical validation of the 25 km³/year model result.
It reinforces why generated runoff must not be relabelled measured sea inflow.

Their Table 5 contains 11 whole-record post-break contrasts, mostly dominated
by Sefidrud, which is already represented in v6. Excluding Sefidrud gives
{literature['table5_non_sefidrud_sum_m3_s']:.2f} m³/s (approximately
{literature['table5_non_sefidrud_approx_km3_year']:.2f} km³/year) over the ten listed
other gauges. Each uses a different break year and record length; **this is
not** 2018–2024 minus 1993–2002 and cannot supply that missing observed contrast.

""" + """

## What this does and does not resolve

- This quantifies only land **outside** the existing eight domains. It does not
  quantify all missing river-mouth flow **inside** them. In particular the Sulak
  regional predictor includes Samur-area climate, but its fitted output targets
  the upstream Kazikumukhskoye Koysu gauge, not the sum of Sulak plus Samur mouth
  discharges. Spatial inclusion cannot establish that Samur's volume is counted.
- Generated runoff does not include explicit routing, irrigation withdrawals,
  deltaic losses or all storage changes. ERA5-Land model bias also means these
  values are not a strict upper bound on true delivery.
- A decline in omitted inflow would contribute a **negative** change to the
  unresolved residual. It cannot by itself explain the positive +34.89 km³/yr
  residual shift. If such declining inflow were added explicitly to the budget,
  the recalculated residual shift would become more positive, not disappear.
- Welch SE in the JSON measures interannual sampling variability of model
  values only. It is not measurement uncertainty or a delivery uncertainty.
- No full 1993–2002 / 2018–2024 observed mouth-flow series was established by
  this diagnostic. Literature comparisons must not be presented as matched
  observations for those two periods.

Sources: HydroBASINS v1c, Lehner & Grill (2013), official Europe levels 2/4/6 and
level-6 pour points; existing original and corrected ERA5-Land files; the
existing eight project domains and HydroLAKES sea polygon. URLs, retrieval
dates and limitations are documented in the new source folder.
"""
    (out / "REPORT.md").write_text(report)
    check_manifest(BASELINE)
    if any(b.sha(ROOT / p) != h for p, h in inputs.items()):
        raise AssertionError("Input changed during diagnostic")
    dump(out / "audit.json", {"date": "2026-11-07", "v6_unchanged": True,
                             "input_sha256": inputs,
                             "output_sha256": {p.name: b.sha(p) for p in sorted(out.iterdir())}})
    print(out)


if __name__ == "__main__":
    main()

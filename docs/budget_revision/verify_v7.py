"""Independent check of v7: raw DAHITI levels, GEBCO pixel volumes, frozen v6 terms.

Shares no storage code with rebuild_v7.py. Volumes come from direct pixel
integration, period rates from the boundary volumes, and the river and P-E
terms from the frozen v6 output.

Run with ds Python: python -B docs/budget_revision/verify_v7.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
V6 = ROOT / "output/budget_revision_20261105_v6"
V7 = ROOT / "output/budget_revision_20261107_v7"
PERIODS = {"1993-2002": (1993, 2002), "2003-2010": (2003, 2010), "2011-2017": (2011, 2017), "2018-2024": (2018, 2024)}
DELTA = "2018-2024 minus 1993-2002"
EARTH_RADIUS_KM = 6371.0088
OFFSETS = {"primary": 0., "datum_-1.0m": -1., "datum_-0.5m": -.5, "datum_+0.5m": .5, "datum_+1.0m": 1.}


def pixel_volumes():
    """GEBCO and smoothed-hypsometry V(h), km³ relative to the deepest pixel, from direct pixel sums.

    GEBCO: 10⁻³ Σ (h − z) a over pixels with z ≤ h. Smoothed: 1 m band means of the
    pixel areas on the pipeline's 0.05 m curve grid, placed at band centres and integrated.
    """
    g = xr.open_dataset(ROOT / "data/bathymetry/gebco_caspian_2026.nc")
    z, lat, lon = g.elevation.values.astype(float), g.lat.values, g.lon.values
    poly = gpd.read_file(ROOT / "data/CaspianSea.gpkg").to_crs(4326).geometry.union_all()
    lon2, lat2 = np.meshgrid(lon, lat)
    inside = shapely.contains_xy(poly, lon2, lat2) & np.isfinite(z)
    dlat, dlon = np.median(np.abs(np.diff(lat))), np.median(np.abs(np.diff(lon)))
    area = EARTH_RADIUS_KM ** 2 * np.deg2rad(dlat) * np.deg2rad(dlon) * np.cos(np.deg2rad(lat2[inside]))
    order = np.argsort(z[inside])
    zs, a = z[inside][order], area[order]
    cum_a, cum_za = np.cumsum(a), np.cumsum(zs * a)
    def volume(h):
        n = np.searchsorted(zs, np.asarray(h, float), side="right")
        return 1e-3 * (np.asarray(h) * cum_a[n - 1] - cum_za[n - 1])
    # The unrounded np.arange steps decide whether integer-elevation pixels are counted.
    grid = np.arange(-35.0, -19.95, 0.05)
    grid_area = cum_a[np.searchsorted(zs, grid, side="right") - 1]
    lv = grid.round(6)
    bands = np.floor(lv)
    centres = np.unique(bands)
    smooth = np.interp(lv, centres + .5, [grid_area[bands == c].mean() for c in centres])
    smooth_v = np.r_[0, np.cumsum(.5 * (smooth[1:] + smooth[:-1]) * np.diff(lv) / 1000)]
    return volume, lambda h: np.interp(h, lv, smooth_v)


def monthly_levels():
    raw = pd.read_csv(ROOT / "data/dahiti/dahiti.csv", parse_dates=["datetime"]).set_index("datetime").wse
    h = raw.resample("MS").mean().reindex(pd.date_range("1992-12-01", "2025-01-01", freq="MS"))
    missing = h.index[h.isna()]
    assert list(missing) == [pd.Timestamp("2021-01-01")], missing
    return h.interpolate(method="time"), raw


def from_ends(v):
    """Period rates from the 1 January volumes that bound each period."""
    out = pd.Series({p: (v[pd.Timestamp(f"{z + 1}-01-01")] - v[pd.Timestamp(f"{a}-01-01")]) / (z - a + 1)
                     for p, (a, z) in PERIODS.items()})
    out[DELTA] = out["2018-2024"] - out["1993-2002"]
    return out


def rates(boundary_volume):
    """Period rates and annual changes from 1 January volumes."""
    years = pd.Series({y: boundary_volume[pd.Timestamp(f"{y + 1}-01-01")] - boundary_volume[pd.Timestamp(f"{y}-01-01")]
                       for y in range(1993, 2025)})
    return from_ends(boundary_volume), years


def welch(annual):
    x, y = annual.loc[1993:2002], annual.loc[2018:2024]
    return float(np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)))


def main():
    volume, smoothed = pixel_volumes()
    h, raw = monthly_levels()
    master = pd.read_csv(V6 / "sea_level_volume_through_202602.csv", index_col=0, parse_dates=True).caspian_level_m
    assert (h - master.reindex(h.index)).abs().max() < 1e-6
    # The frozen levels are stored to 1e-6 m; use them so only the storage method is tested.
    h = master.reindex(h.index)
    edges = ((h.shift(1) + h) / 2).loc["1993-01-01":]
    v6_terms = pd.read_csv(V6 / "budget_annual.csv", index_col=0).loc[1993:2024]
    other = v6_terms.sea_pe_km3_year + v6_terms.river_km3_year

    t7 = pd.read_csv(V7 / "table1_period_budget.csv", index_col=0)
    d7 = pd.read_csv(V7 / "period_changes.csv", index_col=0).loc[DELTA]
    storage, annual = {}, {}
    for case, offset in OFFSETS.items():
        storage[case], annual[case] = rates(pd.Series(volume(edges.values + offset), index=edges.index))
    storage["smoothed_hypsometry"], _ = rates(pd.Series(smoothed(edges.values), index=edges.index))
    np.testing.assert_allclose(storage["primary"][list(PERIODS)], t7.storage, atol=5e-6, rtol=0)
    np.testing.assert_allclose(storage["primary"][DELTA], d7.storage, atol=5e-6, rtol=0)
    residual = annual["primary"] - other
    np.testing.assert_allclose([residual.loc[a:z].mean() for a, z in PERIODS.values()], t7.residual, atol=5e-6, rtol=0)
    print(f"Table 1 storage and residual: pixel volumes agree to 5e-6 (contrast {storage['primary'][DELTA]:+.4f}, residual {residual.loc[2018:].mean() - residual.loc[:2002].mean():+.4f})")

    se = pd.read_csv(V7 / "table2b_interannual_sampling.csv").set_index("component").welch_se_km3_year
    np.testing.assert_allclose([welch(annual["primary"]), welch(residual)], se[["storage", "residual"]], atol=1e-5, rtol=0)
    print(f"Welch SE storage {se['storage']:.3f}, residual {se['residual']:.3f}: reproduced")

    # G-REALM: aligned by the v6 1993–2002 mean difference; ends at 1 January.
    g = pd.read_csv(ROOT / "output/methodology/altimetry_dahiti_vs_grealm_monthly.csv", index_col=0, parse_dates=True)
    level = (g.grealm_cm + (g.dahiti_cm - g.grealm_cm).loc["1993":"2002"].mean()) / 100
    g_edges = ((level.shift(1) + level) / 2).reindex(pd.to_datetime([f"{y}-01-01" for y in (1993, 2003, 2011, 2018, 2025)]))
    storage["grealm_endpoint_comparison"] = from_ends(pd.Series(volume(g_edges.values), index=g_edges.index))
    scen7 = pd.read_csv(V7 / "coherent_budget_scenarios.csv")
    per_case = scen7.groupby(["storage_case", "period"]).storage.agg(["min", "max"])
    assert (per_case["max"] - per_case["min"]).max() < 1e-9
    assert set(storage) == set(per_case.index.levels[0]), set(per_case.index.levels[0]) ^ set(storage)
    for case, s in storage.items():
        np.testing.assert_allclose(s[per_case.loc[case].index], per_case.loc[case, "min"], atol=5e-6, rtol=0)
    print(f"All seven storage cases, all periods: reproduced (smoothed hypsometry {storage['smoothed_hypsometry'][DELTA]:+.4f}, G-REALM {storage['grealm_endpoint_comparison'][DELTA]:+.4f})")

    # Scenarios: frozen v6 rows with the storage of each case replaced independently.
    scen6 = pd.read_csv(V6 / "coherent_budget_scenarios.csv")
    new_storage = scen6.apply(lambda r: storage[r.storage_case][r.period], axis=1)
    residual6to7 = scen6.residual + new_storage - scen6.storage
    delta = residual6to7[scen6.period.eq(DELTA)]
    t2 = pd.read_csv(V7 / "table2_uncertainty_components.csv").set_index("component")
    np.testing.assert_allclose([delta.min(), delta.max()], t2.loc["Residual selected scenarios", ["range_low_km3_year", "range_high_km3_year"]].astype(float), atol=5e-6, rtol=0)
    st = pd.Series(storage).map(lambda s: s[DELTA])
    np.testing.assert_allclose([st.min(), st.max()], t2.loc["Storage", ["range_low_km3_year", "range_high_km3_year"]].astype(float), atol=5e-6, rtol=0)
    print(f"{len(delta):,} scenarios: residual {delta.min():+.3f} to {delta.max():+.3f}; storage cases {st.min():+.3f} to {st.max():+.3f}: reproduced")

    # Bracketing raw solutions at the four principal boundaries.
    stamps = pd.to_datetime(["1993-01-01", "2003-01-01", "2018-01-01", "2025-01-01"])
    level = np.interp(stamps.asi8, raw.sort_index().index.asi8, raw.sort_index().values)
    contrast = lambda v: (v[3] - v[2]) / 7 - (v[1] - v[0]) / 10
    bracket = contrast(volume(level))
    timing = pd.read_csv(V7 / "storage_timing_alternatives.csv").query("period == @DELTA").set_index("method")
    np.testing.assert_allclose(bracket, timing.loc["bracketing_solutions", "storage_km3_year"], atol=5e-6, rtol=0)
    print(f"Bracketing-solution contrast {bracket:+.4f}: reproduced")

    # Bracketing boundaries crossed with the six DAHITI storage cases (Codex closeout, 8 November).
    crossed = {case: contrast(volume(level + offset)) for case, offset in OFFSETS.items()}
    crossed["smoothed_hypsometry"] = contrast(smoothed(level))
    dahiti = scen6[scen6.period.eq(DELTA) & scen6.storage_case.isin(crossed)]
    joint = dahiti.residual + dahiti.storage_case.map(crossed) - dahiti.storage
    closeout = json.loads((ROOT / "output/v7_closeout_20261108/checks.json").read_text())["raw_boundary_crossed_dahti_only"]
    assert len(joint) == closeout["count"] == 25920
    np.testing.assert_allclose([joint.min(), joint.max()], closeout["range"], atol=5e-6, rtol=0)
    print(f"Bracketing boundaries x {len(joint):,} DAHITI combinations: residual {joint.min():+.3f} to {joint.max():+.3f}: matches Codex closeout")

    # Windows: annual storage from boundary volumes, river and P−E from v6.
    windows = pd.read_csv(V7 / "secondary/window_sensitivity.csv")
    for row in windows.itertuples():
        b0, r0 = int(row.baseline[:4]), int(row.recent[:4])
        s = annual["primary"].loc[r0:2024].mean() - annual["primary"].loc[b0:2002].mean()
        r = residual.loc[r0:2024].mean() - residual.loc[b0:2002].mean()
        np.testing.assert_allclose([s, r], [row.storage, row.residual], atol=5e-6, rtol=0)
    print(f"16 windows: residual change {windows.residual.min():+.2f} to {windows.residual.max():+.2f}: reproduced")
    print("All independent v7 checks passed")


if __name__ == "__main__":
    main()

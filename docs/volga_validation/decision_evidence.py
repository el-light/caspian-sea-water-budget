"""Evidence for the professor's open decisions, from independent published series (no pipeline changes).

1. Source of the Volga calibration drift: ERA5-Land basin precipitation vs station (Safarov et al. 2024)
   and GPCC (Duku et al. 2026) precipitation.
2. Table 1 preview with the published composite as the Volga term (periods ending 2024).
3. Non-Volga change vs the CASPCOM seven-river total (Lahijani et al. 2023, to 2018).
4. Sensitivity of the post-2010 validation to the disputed 2024 composite value.
5. Order-of-magnitude Caspian-to-Kara-Bogaz-Gol flow (Ginzburg et al. 2025 levels, GEBCO, ERA5 P-E).
6. Third reanalysis for the over-sea P-E change: MERRA-2 on the NCEP check's polygon and area conventions.
7. Land products for the drift: GLDAS Noah 2.0, MERRA-2, GPCP and TerraClimate v1.1 (ERA5 anomalies, not independent of ERA5).
8. Raw land-product runoff against the composite on common years (GLDAS 2.1 from the corrected robustness-review series),
   and a MERRA-2 land-runoff reconstruction with the same protocol as ERA5-Land.
9. Exploratory Volga water balance: evapotranspiration as P - Q - dS/dt with GRACE storage, matched periods.
10. Satellite-gauge precipitation over the Caspian (GPCP, IMERG) against ERA5 and MERRA-2.

Usage: python docs/volga_validation/decision_evidence.py
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
import xarray as xr
from pyproj import Transformer
from scipy import ndimage
from shapely import contains_xy
from shapely.geometry import box
from shapely.ops import transform

ROOT = Path(__file__).resolve().parents[2]
CORR = ROOT / "output/era5_land_correction_20261025/input_correction_only"
OUT = ROOT / "output/volga_post2010_validation/decision_evidence_20261025"
PKG = ROOT / "output/volga_post2010_validation/figure5_20261025/volga_annual_1993_2025.csv"
PROF_ZIP = ROOT / "prof_sent/ALL_DIGITIZED_CASPIAN_VOLGA_SERIES_CSV_PACKAGE.zip"
GLDAS21 = ROOT / "output/volga_robustness_review/gldas_corrected_monthly.csv"
NONVOLGA = ("kura_aras", "ural", "terek", "sulak", "sefirdroor", "atrek", "emba")
rows: list[dict] = []


def add(item, metric, value):
    rows.append({"item": item, "metric": metric, "value": round(float(value), 3)})


def annual(s: pd.Series) -> pd.Series:
    g = s.groupby(s.index.year).agg(["sum", "count"])
    return g["sum"][g["count"] == 12]


def change(s, a0, a1):
    return s.loc[a0:a1].mean() - s.loc[1993:2002].mean()


def hac_trend(s: pd.Series):
    f = sm.OLS(s.values, sm.add_constant(s.index.values - s.index[0])).fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    return 10 * f.params[1], *(10 * f.conf_int()[1])


def drift(master, lit):
    p = annual(master.p_volga_cm) * 10
    for name, ref, y0 in (("stations", lit.VOLGA_RAIN, 1979), ("gpcc", lit.VOLGA_PIN_P, 1991)):
        for label, s in (("era5land", p), ("reference", ref), ("difference", p - ref)):
            t, lo, hi = hac_trend(s.loc[y0:2020].dropna())
            add("1_drift", f"{name}_{y0}_2020_{label}_trend_mm_per_decade", t)
            add("1_drift", f"{name}_{y0}_2020_{label}_trend_ci_low", lo)
            add("1_drift", f"{name}_{y0}_2020_{label}_trend_ci_high", hi)
    runoff = annual(master.runoff_volga_km3_proxy)
    grdc = annual(master.grdc_volga_volgograd_km3_month)
    for a0, a1 in ((1979, 1992), (1993, 2010)):
        add("1_drift", f"era5land_runoff_km3_{a0}_{a1}", runoff.loc[a0:a1].mean())
        add("1_drift", f"grdc_discharge_km3_{a0}_{a1}", grdc.loc[a0:a1].mean())


def budget_preview(composite):
    t1 = pd.read_csv(CORR / "table1_period_budget.csv").set_index("period")
    periods = {"1993-2002": (1993, 2002), "2003-2010": (2003, 2010), "2011-2017": (2011, 2017), "2018-2024": (2018, 2024)}
    resid = {}
    for per, (a0, a1) in periods.items():
        v = composite.loc[a0:a1].mean()
        resid[per] = t1.loc[per, "residual_km3_year"] - (v - t1.loc[per, "volga_inflow_km3_year"])
        add("2_composite_budget", f"volga_{per}", v)
        add("2_composite_budget", f"residual_{per}", resid[per])
    add("2_composite_budget", "volga_change_2018_2024", change(composite, 2018, 2024))
    add("2_composite_budget", "residual_change_2018_2024_composite", resid["2018-2024"] - resid["1993-2002"])
    add("2_composite_budget", "residual_change_2018_2024_current",
        t1.loc["2018-2024", "residual_km3_year"] - t1.loc["1993-2002", "residual_km3_year"])
    for col in ("sea_pe_km3_year", "nonvolga_inflow_km3_year", "storage_change_km3_year"):
        add("2_composite_budget", f"change_2018_2024_{col}", t1.loc["2018-2024", col] - t1.loc["1993-2002", col])


def nonvolga(master, lit):
    ours = sum(annual(master[f"inflow_{k}_km3_best"]) for k in NONVOLGA)
    for name, s in (("caspcom", lit.OTHER_RIVERS_HR), ("ours", ours)):
        add("3_nonvolga", f"{name}_mean_1993_2002", s.loc[1993:2002].mean())
        add("3_nonvolga", f"{name}_mean_2011_2018", s.loc[2011:2018].mean())
        add("3_nonvolga", f"{name}_change_2011_2018", change(s, 2011, 2018))
    add("3_nonvolga", "annual_r_1993_2018", np.corrcoef(lit.OTHER_RIVERS_HR.loc[1993:2018], ours.loc[1993:2018])[0, 1])


def year_2024(composite, rec):
    yearbook = composite.copy()
    yearbook[2024] = 232.1
    for name, c, a1 in (("composite", composite, 2024), ("yearbook_2024", yearbook, 2024), ("without_2024", composite, 2023)):
        d = pd.concat([c.rename("o"), rec.rename("r")], axis=1).loc[2011:a1].dropna()
        e = d.r - d.o
        add("4_year_2024", f"{name}_r", np.corrcoef(d.o, d.r)[0, 1])
        add("4_year_2024", f"{name}_bias", e.mean())
        add("4_year_2024", f"{name}_rmse", np.sqrt((e ** 2).mean()))
        add("4_year_2024", f"{name}_observed_change_2018_{a1}", change(c, 2018, a1))


def kara_bogaz_gol(lit):
    # West of 53.05 E the low-lying spits join the bay to the Caspian at these thresholds.
    z = xr.open_dataset(ROOT / "data/bathymetry/gebco_caspian_2026.nc").elevation.sel(lat=slice(40.3, 42.4), lon=slice(53.05, 55.2))
    lat = z.lat.values
    cell = (np.deg2rad(15 / 3600) * 6371.0) ** 2 * np.cos(np.deg2rad(lat))[:, None] * np.ones(z.shape)
    labels, _ = ndimage.label(z.values <= -26.5)
    mask = labels == labels[np.abs(lat - 41.2).argmin(), np.abs(z.lon.values - 53.7).argmin()]
    level = lit.GKS25_L_KBG.dropna()
    volume = {y: float((np.clip(h - z.values, 0, None) * mask * cell).sum() / 1000) for y, h in level.items()}
    era = xr.open_dataset(ROOT / "data/era5-caspian-sea/data_stream-moda_stepType-avgad.nc")
    pe = (era.tp + era.e).sel(latitude=slice(42.4, 40.3), longitude=slice(52.9, 55.2))
    frac = xr.DataArray(mask.astype(float), dims=("lat", "lon"), coords={"lat": z.lat, "lon": z.lon})
    frac = frac.interp(lat=pe.latitude, lon=pe.longitude, method="nearest").fillna(0)
    t = pd.to_datetime(pe.valid_time.values)
    monthly = pe.weighted(frac * np.cos(np.deg2rad(pe.latitude))).mean(("latitude", "longitude")).to_series()
    pe_year = (monthly.set_axis(t) * t.days_in_month).groupby(t.year).sum()
    for a0, a1 in ((1993, 2002), (2018, 2025)):
        area = np.mean([cell[(z.values <= level[y]) & mask].sum() for y in range(a0, a1 + 1)])
        dv = (volume[a1] - volume[a0 - 1]) / (a1 - a0 + 1)
        flow = dv - pe_year.loc[a0:a1].mean() * area / 1000
        add("5_kara_bogaz_gol", f"storage_change_km3_{a0}_{a1}", dv)
        add("5_kara_bogaz_gol", f"flow_estimate_km3_{a0}_{a1}", flow)


def stack(pattern: str, group: str | None = None) -> xr.Dataset:
    parts = []
    for path in sorted(ROOT.glob(pattern)):
        with xr.open_dataset(path, group=group) as ds:
            parts.append(ds.load())
    return xr.concat(parts, dim="time")


def month_start(ds):
    return pd.DatetimeIndex([pd.Timestamp(str(t)[:10]) for t in ds.time.values]).to_period("M").to_timestamp()


def merra2_sea_pe(master):
    polygon = gpd.read_file(ROOT / "data/CaspianSea.gpkg").to_crs(4326).geometry.union_all()
    project = Transformer.from_crs(4326, 6933, always_xy=True).transform
    ds = stack("data/merra2/MERRA2_*.tavgM_2d_flx_Nx.*.nc4")
    const = xr.open_dataset(next((ROOT / "data/merra2").glob("MERRA2_*.const_2d_asm_Nx.*.nc4"))).isel(time=0)
    weights = np.array([[transform(project, box(x - .3125, y - .25, x + .3125, y + .25).intersection(polygon)).area / 1e6
                         for x in ds.lon.values] for y in ds.lat.values])
    water = (const.FROCEAN + const.FRLAKE).values
    add("6_merra2", "polygon_weight_on_cells_water_fraction_below_0.5", weights[water < .5].sum() / weights.sum())
    t = month_start(ds)
    factor = t.days_in_month.values * 86400 * .1
    monthly = pd.DataFrame(index=t)
    # PRECTOT is the model precipitation, consistent with EVAP (as for ERA5 and NCEP); PRECTOTCORR is
    # corrected to land gauge analyses for forcing the land surface and is reported only as a sensitivity.
    for label, w in (("polygon", weights), ("water_cells", weights * (water >= .5))):
        for var in ("PRECTOT", "PRECTOTCORR", "EVAP"):
            field = ds[var].transpose("time", "lat", "lon").values
            monthly[f"{label}_{var}_cm"] = (field * w).sum(axis=(1, 2)) / w.sum() * factor
        for var in ("PRECTOT", "PRECTOTCORR"):
            monthly[f"{label}_pe_{var}_cm"] = monthly[f"{label}_{var}_cm"] - monthly[f"{label}_EVAP_cm"]
    era = master[["caspian_area_km2", "pe_sea_cm", "p_sea_cm", "e_sea_cm"]]
    monthly = monthly.join(era, how="inner")
    for col in ("pe_sea_cm", "polygon_pe_PRECTOT_cm", "water_cells_pe_PRECTOT_cm", "polygon_pe_PRECTOTCORR_cm"):
        for basis in ("dynamic", "fixed"):
            area = monthly.caspian_area_km2 if basis == "dynamic" else 376864.0
            km3 = annual(monthly[col] * area * 1e-5)
            for a1 in (2024, 2025):
                add("6_merra2", f"{col}_{basis}_change_2018_{a1}", change(km3, 2018, a1))
    for col in ("polygon_PRECTOT_cm", "polygon_PRECTOTCORR_cm", "polygon_EVAP_cm", "p_sea_cm", "e_sea_cm"):
        add("6_merra2", f"{col}_change_cm_per_year_2018_2024", change(annual(monthly[col]), 2018, 2024))
    era_p = annual(monthly.p_sea_cm).loc[1993:2025]
    for var in ("PRECTOT", "PRECTOTCORR"):
        add("6_merra2", f"{var}_annual_r_with_era5_p_1993_2025", np.corrcoef(annual(monthly[f"polygon_{var}_cm"]).loc[1993:2025], era_p)[0, 1])


def basin_series(ds, polygon, variables):
    lon, lat = np.meshgrid(ds.lon.values, ds.lat.values)
    mask = contains_xy(polygon, lon, lat)
    w = np.cos(np.deg2rad(lat)) * mask
    out = {}
    for v in variables:
        field = ds[v].transpose("time", "lat", "lon").values
        valid = np.isfinite(field) & mask
        out[v] = np.nansum(np.where(valid, field, 0) * w, axis=(1, 2)) / (w * valid).sum(axis=(1, 2))
    return pd.DataFrame(out, index=month_start(ds))


def independent_drift(master, lit):
    volga = gpd.read_file(ROOT / "data/volga/volgashp.shp").to_crs(4326).geometry.union_all()
    gl = stack("data/gldas-noah-2.0/GLDAS_NOAH025_M.A*.020.nc4")
    g = basin_series(gl, volga, ["Qs_acc", "Qsb_acc", "Rainf_f_tavg"])
    days = g.index.days_in_month.values
    area = 1.41076
    gldas_runoff = annual((g.Qs_acc + g.Qsb_acc) * 8 * days) * area
    gldas_p = annual(g.Rainf_f_tavg * 86400 * days)
    me = stack("data/merra2/MERRA2_*.tavgM_2d_flx_Nx.*.nc4")
    m2 = basin_series(me, volga, ["PRECTOTCORR", "PRECTOT"])
    merra_p = annual(m2.PRECTOTCORR * 86400 * m2.index.days_in_month.values)
    merra_model_p = annual(m2.PRECTOT * 86400 * m2.index.days_in_month.values)
    era_runoff = annual(master.runoff_volga_km3_proxy)
    era_p = annual(master.p_volga_cm) * 10
    grdc = annual(master.grdc_volga_volgograd_km3_month)
    tc = {v: annual(basin_series(stack(f"data/terraclimate/TerraClimate_{v}_*.nc"), volga, [v])[v]) for v in ("ppt", "q")}
    gp = basin_series(stack("data/gpcp-v3.3/GPCPMON_L3_*.nc4"), volga, ["sat_gauge_precip"])
    gpcp_p = annual(gp.sat_gauge_precip * gp.index.days_in_month.values)
    lnd = basin_series(stack("data/merra2/MERRA2_*.tavgM_2d_lnd_Nx.*.nc4"), volga, ["RUNOFF", "BASEFLOW"])
    merra_runoff = annual((lnd.RUNOFF + lnd.BASEFLOW) * 86400 * lnd.index.days_in_month.values) * area
    pct = lambda s, a0: 100 * (s.loc[1993:2010].mean() / s.loc[a0:1992].mean() - 1)
    add("7_drift", "calibration_era_change_pct_grdc_discharge", pct(grdc, 1980))
    for name, s, a0 in (("era5land_runoff", era_runoff, 1980), ("terraclimate_runoff", tc["q"], 1980), ("merra2_runoff", merra_runoff, 1980),
                        ("gldas20_runoff", gldas_runoff, 1980), ("era5land_p", era_p, 1980), ("terraclimate_p", tc["ppt"], 1980),
                        ("merra2_p", merra_p, 1980), ("gldas20_p", gldas_p, 1980), ("stations_p", lit.VOLGA_RAIN, 1980), ("gpcp_p", gpcp_p, 1983)):
        add("7_drift", f"calibration_era_change_pct_{name}", pct(s, a0))
    for name, runoff in (("era5land", era_runoff), ("gldas20", gldas_runoff), ("terraclimate", tc["q"] * area), ("merra2", merra_runoff)):
        d = pd.concat([grdc.rename("q"), runoff.rename("r")], axis=1).loc[1979:2010].dropna()
        b, a = np.polyfit(d.r, d.q, 1)
        res = a + b * d.r - d.q
        add("7_drift", f"{name}_runoff_km3_1979_1992", runoff.loc[1979:1992].mean())
        add("7_drift", f"{name}_runoff_km3_1993_2010", runoff.loc[1993:2010].mean())
        add("7_drift", f"{name}_annual_r_vs_grdc_1979_2010", np.corrcoef(d.r, d.q)[0, 1])
        add("7_drift", f"{name}_annual_fit_residual_1979_1992", res.loc[:1992].mean())
        add("7_drift", f"{name}_annual_fit_residual_1993_2010", res.loc[1993:].mean())
    stations = lit.VOLGA_RAIN
    for name, p, y0, y1 in (("gldas20_forcing", gldas_p, 1979, 2014), ("merra2", merra_p, 1980, 2020),
                            ("merra2_model", merra_model_p, 1980, 2020), ("era5land", era_p, 1980, 2020),
                            ("terraclimate", tc["ppt"], 1980, 2020), ("gpcp", gpcp_p, 1983, 2020), ("gpcc", lit.VOLGA_PIN_P, 1991, 2020)):
        for label, s in (("own", p), ("minus_stations", p - stations)):
            t, lo, hi = hac_trend(s.loc[y0:y1].dropna())
            add("7_drift", f"{name}_p_{label}_trend_{y0}_{y1}_mm_per_decade", t)
            add("7_drift", f"{name}_p_{label}_trend_ci_low", lo)
            add("7_drift", f"{name}_p_{label}_trend_ci_high", hi)
    for name, p in (("era5land", era_p), ("merra2", merra_p), ("merra2_model", merra_model_p), ("terraclimate", tc["ppt"]),
                    ("gpcp", gpcp_p), ("gpcc", lit.VOLGA_PIN_P), ("stations", stations)):
        for a0, a1 in ((1993, 2002), (2003, 2010), (2018, 2020), (2018, 2024)):
            if p.loc[a0:a1].notna().sum() == a1 - a0 + 1:
                add("7_drift", f"{name}_p_mean_{a0}_{a1}", p.loc[a0:a1].mean())


def reconstruction_check(master, composite, popov):
    """Frozen-protocol monthly OLS on GRDC (1980-2010) for ERA5-Land and MERRA-2 land runoff."""
    volga = gpd.read_file(ROOT / "data/volga/volgashp.shp").to_crs(4326).geometry.union_all()
    lnd = basin_series(stack("data/merra2/MERRA2_*.tavgM_2d_lnd_Nx.*.nc4"), volga, ["RUNOFF", "BASEFLOW"])
    merra = (lnd.RUNOFF + lnd.BASEFLOW) * 86400 * lnd.index.days_in_month.values * 1.41076
    grdc = master.grdc_volga_volgograd_km3_month
    obs = annual(grdc)
    tc_q = basin_series(stack("data/terraclimate/TerraClimate_q_*.nc"), volga, ["q"]).q
    gldas = pd.read_csv(GLDAS21, index_col=0, parse_dates=True).runoff_km3_month
    raw = {name: annual(x) for name, x in (("era5land", master.runoff_volga_km3_proxy), ("merra2", merra),
                                           ("gldas21", gldas), ("terraclimate", tc_q))}
    years = composite.loc[1993:2024].index
    for s in raw.values():
        years = years.intersection(s.index)
    add("8_reconstruction", "raw_runoff_common_years_n", len(years))
    add("8_reconstruction", "raw_runoff_common_years_first", years.min())
    for name, s in raw.items():
        add("8_reconstruction", f"{name}_raw_runoff_annual_r_with_composite_common_years", np.corrcoef(composite[years], s[years])[0, 1])
        for a0, a1 in ((1993, 2002), (2003, 2010)):
            if s.loc[a0:a1].size == a1 - a0 + 1:
                add("8_reconstruction", f"{name}_raw_runoff_change_pct_2018_2024_vs_{a0}_{a1}", 100 * (s.loc[2018:2024].mean() / s.loc[a0:a1].mean() - 1))
    for a0, a1 in ((1993, 2002), (2003, 2010)):
        add("8_reconstruction", f"composite_change_pct_2018_2024_vs_{a0}_{a1}", 100 * (composite.loc[2018:2024].mean() / composite.loc[a0:a1].mean() - 1))
    for name, x in (("era5land", master.runoff_volga_km3_proxy), ("merra2", merra)):
        def predict(train_end, years):
            j = pd.concat([grdc.rename("q"), x.rename("x")], axis=1).loc["1980":str(train_end)].dropna()
            b, a = np.polyfit(j.x, j.q, 1)
            return annual(a + b * x).reindex(years)
        dev = pd.concat([predict(end, list(range(end + 1, end + 6))) for end in (1989, 1994, 1999)])
        for label, pred in (("dev_1990_2004", dev), ("terminal_2005_2010", predict(2004, list(range(2005, 2011))))):
            e = (pred - obs).dropna()
            add("8_reconstruction", f"{name}_{label}_rmse", np.sqrt((e ** 2).mean()))
            add("8_reconstruction", f"{name}_{label}_bias", e.mean())
        rec = predict(2010, list(range(1980, 2026)))
        res = (rec - obs).dropna()
        add("8_reconstruction", f"{name}_residual_1980_1992", res.loc[:1992].mean())
        add("8_reconstruction", f"{name}_residual_1993_2010", res.loc[1993:].mean())
        for ref_name, ref in (("composite", composite), ("popov", popov)):
            d = pd.concat([ref.rename("o"), rec.rename("r")], axis=1).loc[2011:2024].dropna()
            e = d.r - d.o
            add("8_reconstruction", f"{name}_vs_{ref_name}_2011_2024_r", np.corrcoef(d.o, d.r)[0, 1])
            add("8_reconstruction", f"{name}_vs_{ref_name}_2011_2024_bias", e.mean())
            add("8_reconstruction", f"{name}_vs_{ref_name}_2011_2024_rmse", np.sqrt((e ** 2).mean()))
        add("8_reconstruction", f"{name}_change_2018_2024", change(rec, 2018, 2024))
        add("8_reconstruction", f"{name}_change_2011_2017", change(rec, 2011, 2017))


def basin_water_balance(master, composite):
    """Exploratory Volga evapotranspiration as P - Q - dS/dt on periods fully covered by GRACE (2003-2010, 2019-2024).

    Each GRACE solution keeps its own mid-time (some months have two, others none). dS/dt is the storage change
    between the interpolated 1 January values, with the JPL mascon uncertainty treated as fully correlated over
    the basin; a harmonic-plus-trend fit within each period is the sensitivity.
    """
    volga = gpd.read_file(ROOT / "data/volga/volgashp.shp").to_crs(4326).geometry.union_all()
    g = xr.open_dataset(ROOT / "data/GRCTellus.JPL.200204_202505.GLO.RL06.3M.MSCNv04CRI.nc").sel(lat=slice(45, 63), lon=slice(30, 64))
    lon, lat = np.meshgrid(g.lon.values, g.lat.values)
    w = np.cos(np.deg2rad(lat)) * contains_xy(volga, lon, lat)
    tws, sigma = ((g[v].values * 10 * w).sum(axis=(1, 2)) / w.sum() for v in ("lwe_thickness", "uncertainty"))
    t = pd.DatetimeIndex(g.time.values)
    year = t.year + (t.dayofyear - .5) / np.where(t.is_leap_year, 366, 365)

    def trend(a, b):
        k = (year >= a) & (year < b + 1)
        x = year[k] - a
        design = np.column_stack([np.ones_like(x), x] + [f(2 * np.pi * h * x) for h in (1, 2) for f in (np.cos, np.sin)])
        return np.linalg.lstsq(design, tws[k], rcond=None)[0][1]

    def endpoint(a, b):
        s0, s1 = np.interp([a, b + 1], year, tws)
        e0, e1 = np.interp([a, b + 1], year, sigma)
        return (s1 - s0) / (b - a + 1), np.hypot(e0, e1) / (b - a + 1)

    add("9_water_balance", "grace_tws_trend_2003_2024_mm_per_year", trend(2003, 2024))
    flx = basin_series(stack("data/merra2/MERRA2_*.tavgM_2d_flx_Nx.*.nc4"), volga, ["PRECTOTCORR"])
    gp = basin_series(stack("data/gpcp-v3.3/GPCPMON_L3_*.nc4"), volga, ["sat_gauge_precip"])
    tc = {v: basin_series(stack(f"data/terraclimate/TerraClimate_{v}_*.nc"), volga, [v])[v] for v in ("ppt", "aet")}
    precip = {"merra2_corrected": annual(flx.PRECTOTCORR * flx.index.days_in_month.values * 86400),
              "gpcp": annual(gp.sat_gauge_precip * gp.index.days_in_month.values),
              "terraclimate": annual(tc["ppt"]), "era5land": annual(master.p_volga_cm) * 10}
    model_et = {"era5land_et": -annual(master.e_volga_cm) * 10, "gldas21_et": annual(master.gldas_volga_evap_mm_month),
                "terraclimate_aet": annual(tc["aet"])}
    q = composite / 1.41076
    (a0, b0), (a1, b1) = epochs = ((2003, 2010), (2019, 2024))
    ds = {}
    for a, b in epochs:
        ds[a], err = endpoint(a, b)
        add("9_water_balance", f"discharge_mm_{a}_{b}", q.loc[a:b].mean())
        add("9_water_balance", f"grace_dsdt_endpoint_mm_per_year_{a}_{b}", ds[a])
        add("9_water_balance", f"grace_dsdt_endpoint_sigma_{a}_{b}", err)
        add("9_water_balance", f"grace_dsdt_trend_mm_per_year_{a}_{b}", trend(a, b))
        for name, p in precip.items():
            add("9_water_balance", f"{name}_p_mm_{a}_{b}", p.loc[a:b].mean())
    add("9_water_balance", "grace_et_change_sigma_mm", np.hypot(endpoint(a0, b0)[1], endpoint(a1, b1)[1]))
    for name, p in precip.items():
        dpq = p.loc[a1:b1].mean() - p.loc[a0:b0].mean() - (q.loc[a1:b1].mean() - q.loc[a0:b0].mean())
        add("9_water_balance", f"{name}_balance_et_change_mm", dpq - (ds[a1] - ds[a0]))
        add("9_water_balance", f"{name}_balance_et_change_mm_trend_dsdt", dpq - (trend(a1, b1) - trend(a0, b0)))
    for name, s in model_et.items():
        add("9_water_balance", f"{name}_change_mm", s.loc[a1:b1].mean() - s.loc[a0:b0].mean())


def sea_precipitation(master):
    """Satellite-gauge precipitation over the Caspian polygon (GPCP, IMERG) against ERA5 and MERRA-2."""
    polygon = gpd.read_file(ROOT / "data/CaspianSea.gpkg").to_crs(4326).geometry.union_all()
    project = Transformer.from_crs(4326, 6933, always_xy=True).transform

    def polygon_mean(ds, var, dlon, dlat):
        w = np.array([[transform(project, box(x - dlon, y - dlat, x + dlon, y + dlat).intersection(polygon)).area
                       for x in ds.lon.values] for y in ds.lat.values])
        field = ds[var].transpose("time", "lat", "lon").values
        return pd.Series((field * w).sum(axis=(1, 2)) / w.sum(), index=month_start(ds)), w

    gp, w = polygon_mean(stack("data/gpcp-v3.3/GPCPMON_L3_*.nc4"), "sat_gauge_precip", .25, .25)
    gw, _ = polygon_mean(stack("data/gpcp-v3.3/GPCPMON_L3_*.nc4"), "gauge_relative_weight", .25, .25)
    im, _ = polygon_mean(stack("data/imerg-v07/3B-MO.MS.MRG.3IMERG.*.HDF5", group="Grid"), "precipitation", .05, .05)
    flx = stack("data/merra2/MERRA2_*.tavgM_2d_flx_Nx.*.nc4")
    me, _ = polygon_mean(flx, "PRECTOT", .3125, .25)
    me_e, _ = polygon_mean(flx, "EVAP", .3125, .25)
    gp_cm = gp * gp.index.days_in_month.values / 10
    evap = {"era5": -master.e_sea_cm, "merra2": me_e * 86400 * me_e.index.days_in_month.values / 10}
    for name, e in evap.items():
        pe = annual((gp_cm - e).dropna() * master.caspian_area_km2 * 1e-5)
        add("10_sea_precipitation", f"pe_gpcp_p_{name}_e_dynamic_change_2018_2024", change(pe, 2018, 2024))
    cm = {"gpcp": annual(gp * gp.index.days_in_month.values / 10), "imerg": annual(im * 24 * im.index.days_in_month.values / 10),
          "merra2": annual(me * 86400 * me.index.days_in_month.values / 10), "era5": annual(master.p_sea_cm)}
    add("10_sea_precipitation", "gpcp_mean_gauge_relative_weight_percent", gw.mean())
    for name, s in cm.items():
        add("10_sea_precipitation", f"{name}_p_cm_2001_2010", s.loc[2001:2010].mean())
        add("10_sea_precipitation", f"{name}_change_cm_2018_2024_vs_2001_2010", s.loc[2018:2024].mean() - s.loc[2001:2010].mean())
        if name != "imerg":
            add("10_sea_precipitation", f"{name}_change_cm_2018_2024_vs_1993_2002", change(s, 2018, 2024))
        d = pd.concat([s.rename("x"), cm["era5"].rename("e")], axis=1).loc[2001:2024].dropna()
        add("10_sea_precipitation", f"{name}_annual_r_with_era5_2001_2024", np.corrcoef(d.x, d.e)[0, 1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(CORR / "caspian_master_monthly_dataset.csv", index_col=0, parse_dates=True)
    with zipfile.ZipFile(PROF_ZIP) as z:
        lit = pd.read_csv(io.BytesIO(z.read("Master_Annual_Long.csv")), encoding="utf-8-sig")
    lit = lit.pivot_table(index="Year", columns="Series_ID", values="Value")
    pkg = pd.read_csv(PKG, index_col=0)
    composite = pkg.published_composite_km3.dropna()
    drift(master, lit)
    budget_preview(composite)
    nonvolga(master, lit)
    year_2024(composite, pkg.reconstruction_km3)
    kara_bogaz_gol(lit)
    merra2_sea_pe(master)
    independent_drift(master, lit)
    reconstruction_check(master, composite, pkg.popov_pavlova_2025_km3.dropna())
    basin_water_balance(master, composite)
    sea_precipitation(master)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "decision_evidence.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

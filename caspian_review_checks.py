"""Calendar-safe diagnostics shared by the isolated methodological review."""
from __future__ import annotations

import numpy as np
import pandas as pd


def monthly_ordinals(index):
    if not isinstance(index, pd.DatetimeIndex) or index.hasnans:
        raise ValueError("A valid monthly DatetimeIndex is required")
    periods = index.to_period("M")
    if periods.has_duplicates or not periods.is_monotonic_increasing:
        raise ValueError("Months must be unique and sorted")
    return periods.asi8


def calendar_block_starts(index, block):
    """Positions whose entire block is consecutive calendar months, not rows."""
    ordinals = monthly_ordinals(index)
    if not isinstance(block, (int, np.integer)) or block < 1 or block > len(index):
        raise ValueError("Invalid monthly block length")
    starts = np.array([i for i in range(len(index) - block + 1)
                       if np.all(np.diff(ordinals[i:i + block]) == 1)], dtype=int)
    if not len(starts):
        raise ValueError("No complete consecutive calendar block")
    return starts


def calendar_lag(series, months):
    monthly_ordinals(series.index)
    if not isinstance(months, (int, np.integer)) or months < 0:
        raise ValueError("Lag must be a nonnegative number of months")
    shifted = series.copy()
    shifted.index = (series.index.to_period("M") + months).to_timestamp()
    return shifted


def complete_annual(series):
    """No partial years, duplicated months, or infinity presented as totals."""
    monthly_ordinals(series.index)
    if np.isinf(series.to_numpy(dtype=float)).any():
        raise ValueError("Infinite monthly value")
    return series.groupby(series.index.year).sum(min_count=12)


def epoch_mean(series, first, last):
    annual = complete_annual(series).reindex(range(first, last + 1))
    if annual.isna().any():
        raise ValueError(f"Incomplete epoch {first}-{last}")
    return float(annual.mean())


def ncep_flux_cm_month(precipitation, latent_heat, latent_heat_j_kg=2.5e6):
    """Mean kg/m²/s and upward W/m² to monthly cm water equivalent.

    A constant vaporization latent heat is an explicit approximation, including
    in ice-affected months. This is not a measured evaporation series.
    """
    monthly_ordinals(precipitation.index)
    if not precipitation.index.equals(latent_heat.index):
        raise ValueError("Precipitation and latent heat months differ")
    if not np.isfinite(latent_heat_j_kg) or latent_heat_j_kg <= 0:
        raise ValueError("Positive latent heat required")
    factor = precipitation.index.days_in_month * 86400 * .1
    return pd.DataFrame({"p_cm": precipitation * factor,
                         "e_loss_cm": latent_heat / latent_heat_j_kg * factor})


def ncep_polygon_monthly(root):
    """Polygon-weighted native NCEP fields, with land-cell sensitivity.

    Midpoint cell bounds on the supplied Gaussian grid; intersection areas in
    EPSG:6933. The water-only case is a mask sensitivity, not an observation or
    a reconstruction of the unrepresented coastal lake area.
    """
    import geopandas as gpd
    import xarray as xr
    from pyproj import Transformer
    from shapely.geometry import box
    from shapely.ops import transform

    geoms = gpd.read_file(root / "data/CaspianSea.gpkg").to_crs(4326).geometry
    polygon = geoms.union_all()
    project = Transformer.from_crs(4326, 6933, always_xy=True).transform
    with xr.open_dataset(root / "data/ncep/prate.sfc.mon.mean.nc") as ds_p, \
         xr.open_dataset(root / "data/ncep/lhtfl.sfc.mon.mean.nc") as ds_e, \
         xr.open_dataset(root / "data/ncep/land.sfc.gauss.nc") as ds_m:
        if ds_p.prate.attrs.get("units") != "Kg/m^2/s" or ds_e.lhtfl.attrs.get("units") != "W/m^2":
            raise ValueError("Unexpected native NCEP units")
        p, e = xr.align(ds_p.prate, ds_e.lhtfl, join="exact")
        land = ds_m.land.isel(time=0, drop=True)
        if not land.lat.equals(p.lat) or not land.lon.equals(p.lon):
            raise ValueError("NCEP mask/flux grids differ")
        lats, lons = p.lat.values.astype(float), p.lon.values.astype(float)
        if not (np.all(np.diff(lats) < 0) and np.all(np.diff(lons) > 0)):
            raise ValueError("Unexpected NCEP grid order")
        lat_edges = np.r_[90., (lats[:-1] + lats[1:]) / 2, -90.]
        lon_edges = np.r_[lons[0] - (lons[1]-lons[0])/2,
                          (lons[:-1]+lons[1:])/2, lons[-1]+(lons[-1]-lons[-2])/2]
        west, south, east, north = polygon.bounds
        ii = np.flatnonzero((lat_edges[:-1] > south) & (lat_edges[1:] < north))
        jj = np.flatnonzero((lon_edges[:-1] < east) & (lon_edges[1:] > west))
        z_p, z_e = p.isel(lat=ii, lon=jj).load(), e.isel(lat=ii, lon=jj).load()
        lm = land.isel(lat=ii, lon=jj).values
        weights = np.zeros((len(ii), len(jj)))
        cells = []
        for a, i in enumerate(ii):
            for b, j in enumerate(jj):
                cell = box(lon_edges[j], lat_edges[i+1], lon_edges[j+1], lat_edges[i])
                area = transform(project, cell.intersection(polygon)).area / 1e6
                weights[a, b] = area
                if area > 0:
                    if lm[a, b] not in (0., 1.):
                        raise ValueError("Unexpected NCEP land-mask code")
                    cells.append({"latitude": lats[i], "longitude": lons[j],
                                  "overlap_area_km2": area, "native_land": int(lm[a, b])})
        polygon_area = transform(project, polygon).area / 1e6
        if not np.isclose(weights.sum(), polygon_area, atol=.01, rtol=0):
            raise ValueError("Incomplete polygon coverage")
        monthly = pd.DataFrame(index=pd.DatetimeIndex(z_p.time.values, name="date"))
        for label, w in (("polygon", weights), ("native_water", weights*(lm == 0))):
            selected = w > 0
            if not selected.any():
                raise ValueError("Empty NCEP spatial support")
            means = []
            for z in (z_p, z_e):
                values = z.transpose("time", "lat", "lon").values[:, selected]
                if not np.isfinite(values).all():
                    raise ValueError("Missing NCEP cell: do not silently renormalize")
                means.append(pd.Series((values*w[selected]).sum(axis=1)/w.sum(), index=monthly.index))
            flux = ncep_flux_cm_month(*means)
            monthly[f"{label}_precip_kg_m2_s"] = means[0]
            monthly[f"{label}_latent_heat_w_m2"] = means[1]
            monthly[f"{label}_p_cm"] = flux.p_cm
            monthly[f"{label}_e_loss_cm"] = flux.e_loss_cm
            monthly[f"{label}_pe_cm"] = flux.p_cm - flux.e_loss_cm
    cells = pd.DataFrame(cells)
    meta = {"polygon_area_km2": polygon_area,
            "cell_intersection_area_sum_km2": float(weights.sum()),
            "area_partition_difference_km2": float(weights.sum() - polygon_area),
            "n_overlap_cells": len(cells), "n_native_water_cells": int((cells.native_land == 0).sum()),
            "native_land_overlap_fraction": float(cells.loc[cells.native_land == 1, "overlap_area_km2"].sum()/weights.sum()),
            "latent_heat_j_kg": 2.5e6,
            "weights": "Midpoint native cell bounds; polygon intersection area in EPSG:6933"}
    return monthly, cells, meta


def pe_comparison(master, ncep, reference_area=376864.):
    """Both products on identical monthly dynamic and fixed area conventions."""
    monthly_ordinals(master.index)
    monthly_ordinals(ncep.index)
    monthly = master[["caspian_area_km2", "pe_sea_cm"]].loc["1993-01-01":"2025-12-01"].copy()
    expected = pd.date_range("1993-01-01", "2025-12-01", freq="MS")
    if not monthly.index.equals(expected) or monthly.isna().any().any():
        raise ValueError("Missing ERA5 flux/area month")
    monthly = monthly.rename(columns={"pe_sea_cm": "era5_pe_cm"}).join(ncep)
    cols = ("era5_pe_cm", "polygon_pe_cm", "native_water_pe_cm")
    if not np.isfinite(monthly[list(cols)].to_numpy()).all() or (monthly.caspian_area_km2 <= 0).any():
        raise ValueError("Incomplete paired atmospheric comparison")
    rows = []
    for column in cols:
        for basis in ("dynamic_area", "fixed_area"):
            area = monthly.caspian_area_km2 if basis == "dynamic_area" else reference_area
            name = f"{column}_{basis}_km3_month"
            monthly[name] = monthly[column] * area * 1e-5
            base, recent = epoch_mean(monthly[name], 1993, 2002), epoch_mean(monthly[name], 2018, 2025)
            rows.append({"series": column, "area_basis": basis, "base_years": 10, "recent_years": 8,
                         "baseline_km3_year": base, "recent_km3_year": recent,
                         "change_km3_year": recent - base})
    return monthly, pd.DataFrame(rows)

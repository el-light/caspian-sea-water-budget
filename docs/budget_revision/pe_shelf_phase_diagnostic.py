"""Over-sea P−E on the retreating shelf and storage-change phase; never changes the frozen v6 budget.

1. Flux depth: v6 multiplies the mean ERA5 P−E depth over the HydroLAKES cells
   by the GEBCO area A(h_t). Here every ERA5 cell keeps its own depth and is
   weighted by its own GEBCO wet area below h_t inside the polygon.
2. Phase: v6 differences volumes at monthly mean levels (mid-month). Here the
   storage change uses end-of-month levels, the mean of consecutive months.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr

from docs.budget_revision import rebuild as b
from docs.budget_revision.relabel_v6_figures import BASELINE, check_manifest

ERA5 = ROOT / "data/era5-caspian-sea/data_stream-moda_stepType-avgad.nc"
GEBCO = ROOT / "data/bathymetry/gebco_caspian_2026.nc"
POLYGON = ROOT / "data/CaspianSea.gpkg"
CURVE = ROOT / "output/source_layers/gebco_caspian_hypsometry_curve.csv"
EARTH_RADIUS_KM = 6371.0088  # as in build_caspian_optimized_pipeline.py
NORTH = 44.5  # approximate southern limit of the shallow Northern Caspian


def era5_depth_cm():
    """ERA5 monthly-mean P−E (m/day) as monthly totals in cm, per grid cell."""
    ds = xr.open_dataset(ERA5)
    dates = pd.DatetimeIndex(ds.valid_time.values).to_period("M").to_timestamp()
    depth = (ds.tp + ds.e).values * 100 * dates.days_in_month.values[:, None, None]
    return depth, dates, ds.latitude.values, ds.longitude.values


def wet_pixels(lat, lon):
    """GEBCO pixels inside the polygon with their area and ERA5 cell index."""
    g = xr.open_dataset(GEBCO)
    z, glat, glon = g.elevation.values.astype(float), g.lat.values, g.lon.values
    poly = gpd.read_file(POLYGON).to_crs(4326).geometry.union_all()
    lon2, lat2 = np.meshgrid(glon, glat)
    inside = shapely.contains_xy(poly, lon2, lat2) & np.isfinite(z)
    dlat, dlon = np.median(np.abs(np.diff(glat))), np.median(np.abs(np.diff(glon)))
    area = EARTH_RADIUS_KM**2 * np.deg2rad(dlat) * np.deg2rad(dlon) * np.cos(np.deg2rad(lat2))
    row = np.rint((lat[0] - lat2[inside]) / (lat[0] - lat[1])).astype(int)
    col = np.rint((lon2[inside] - lon[0]) / (lon[1] - lon[0])).astype(int)
    beyond = (row < 0) | (row >= len(lat)) | (col < 0) | (col >= len(lon))
    # A few pixels at 47.127° N lie just past the ERA5 grid; they join the nearest cell.
    if area[inside][beyond].sum() > 1:
        raise ValueError("Polygon extends beyond the ERA5 grid")
    row, col = np.clip(row, 0, len(lat) - 1), np.clip(col, 0, len(lon) - 1)
    return z[inside], area[inside], row * len(lon) + col


def cell_resolved_pe(master):
    depth, dates, lat, lon = era5_depth_cm()
    z, area, cell = wet_pixels(lat, lon)
    cells = len(lat) * len(lon)
    lon2, lat2 = np.meshgrid(lon, lat)
    centre_inside = shapely.contains_xy(gpd.read_file(POLYGON).to_crs(4326).geometry.union_all(), lon2, lat2).ravel()
    north = (lat2 >= NORTH).ravel()
    depth = pd.DataFrame(depth.reshape(len(dates), cells), index=dates)
    rows = []
    for date in b.DATES:
        h = master.caspian_level_m[date]
        wet = np.bincount(cell, weights=area * (z <= h), minlength=cells)
        f = depth.loc[date].values
        if not np.isfinite(f[wet > 0]).all():
            raise ValueError(f"Missing ERA5 depth in a wet cell, {date:%Y-%m}")
        rows.append({"date": date, "wet_area_km2": wet.sum(),
                     "cell_resolved_km3": float((f * wet).sum() * 1e-5),
                     "north_depth_cm": float((f * wet)[north].sum() / wet[north].sum()),
                     "middle_south_depth_cm": float((f * wet)[~north].sum() / wet[~north].sum()),
                     "north_wet_area_km2": float(wet[north].sum()),
                     "wet_area_in_cells_centred_outside_km2": float(wet[~centre_inside].sum())})
    out = pd.DataFrame(rows).set_index("date")
    out["primary_km3"] = master.pe_sea_cm.reindex(b.DATES) * master.caspian_area_km2.reindex(b.DATES) * 1e-5
    out["hypsometry_area_km2"] = master.caspian_area_km2.reindex(b.DATES)
    if (out.wet_area_km2 / out.hypsometry_area_km2 - 1).abs().max() > 1e-6:
        raise AssertionError("Cell wet areas do not reproduce the hypsometric area")
    return out


def phase(master):
    curve = pd.read_csv(CURVE)
    volume = lambda h: pd.Series(np.interp(h, curve.level_m, curve.volume_km3), index=h.index)
    h = master.caspian_level_m.loc["1992-12":"2025-01"]
    if h.isna().any():
        raise ValueError("Missing levels")
    end = (h + h.shift(-1)).iloc[:-1] / 2
    out = pd.DataFrame({"primary_km3": master.caspian_storage_change_km3.reindex(b.DATES),
                        "mid_month_curve_km3": volume(h).diff().reindex(b.DATES),
                        "end_of_month_km3": volume(end).diff().reindex(b.DATES)})
    if (out.mid_month_curve_km3 - out.primary_km3).abs().max() > 0.5:
        raise AssertionError("Curve interpolation does not reproduce v6 storage")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    protected = check_manifest(BASELINE)
    sources = [Path(__file__), Path(b.__file__), b.MASTER, ERA5, GEBCO, POLYGON, CURVE, BASELINE / "budget_monthly.csv"]
    inputs = {str(p.relative_to(ROOT)): b.sha(p) for p in sources}
    master = b.read_monthly(b.MASTER)
    budget = pd.read_csv(BASELINE / "budget_monthly.csv", index_col=0, parse_dates=True)

    pe = cell_resolved_pe(master)
    if (pe.primary_km3 - budget.sea_pe_km3_month.reindex(b.DATES)).abs().max() > 1e-4:
        raise AssertionError("Primary P−E does not reproduce v6")
    storage = phase(master)

    periods = pd.DataFrame({
        "pe_primary_km3_year": b.period_values(pe.primary_km3),
        "pe_cell_resolved_km3_year": b.period_values(pe.cell_resolved_km3),
        "storage_primary_km3_year": b.period_values(storage.primary_km3),
        "storage_mid_month_curve_km3_year": b.period_values(storage.mid_month_curve_km3),
        "storage_end_of_month_km3_year": b.period_values(storage.end_of_month_km3)})
    periods["pe_difference_km3_year"] = periods.pe_cell_resolved_km3_year - periods.pe_primary_km3_year
    periods["storage_phase_difference_km3_year"] = periods.storage_end_of_month_km3_year - periods.storage_mid_month_curve_km3_year
    # Residual = storage − P−E − river, so its change moves by −ΔP−E and by +Δstorage.
    periods["residual_shift_from_pe_km3_year"] = -periods.pe_difference_km3_year
    periods["residual_shift_from_phase_km3_year"] = periods.storage_phase_difference_km3_year

    depths = pd.DataFrame({label: {"north_depth_cm_year": pe.north_depth_cm.loc[f"{a}":f"{z}"].sum() / (z - a + 1),
                                   "middle_south_depth_cm_year": pe.middle_south_depth_cm.loc[f"{a}":f"{z}"].sum() / (z - a + 1),
                                   "north_wet_area_km2": pe.north_wet_area_km2.loc[f"{a}":f"{z}"].mean(),
                                   "wet_area_km2": pe.wet_area_km2.loc[f"{a}":f"{z}"].mean()}
                           for label, (a, z) in b.PERIODS.items()}).T
    difference = storage.end_of_month_km3 - storage.mid_month_curve_km3
    seasonal = difference.groupby(difference.index.month).mean().rename("end_minus_mid_km3_month")

    out.mkdir(parents=True)
    pe.to_csv(out / "pe_monthly.csv")
    storage.to_csv(out / "storage_phase_monthly.csv")
    periods.to_csv(out / "period_values.csv")
    depths.to_csv(out / "pe_depth_north_vs_south.csv")
    seasonal.to_csv(out / "storage_phase_seasonal_cycle.csv")

    d = periods.loc[b.DELTA]
    early, late = depths.loc["1993-2002"], depths.loc["2018-2024"]
    report = f"""# Over-sea P−E on the retreating shelf and storage-change phase

7 November 2026. Diagnostic only: the frozen v6 budget, its scenarios and the manuscript inputs are unchanged.

## 1. Cell-resolved P−E over the wet area

In each of the {len(pe)} months of 1993–2024, v6 multiplies the mean ERA5 P−E depth over the HydroLAKES cells by the GEBCO area. Here each 0.25° ERA5 cell keeps its own depth and is weighted by its GEBCO wet area (pixels inside the HydroLAKES polygon with elevation at or below the monthly level). The cell wet areas sum to the hypsometric area in every month (relative difference below 1e-6), so only the spatial distribution of the depth changes.

| Quantity, km³/yr | 1993–2002 | 2018–2024 | Change |
|---|---:|---:|---:|
| P−E, v6 (mean depth × area) | {periods.pe_primary_km3_year['1993-2002']:.2f} | {periods.pe_primary_km3_year['2018-2024']:.2f} | {d.pe_primary_km3_year:+.2f} |
| P−E, cell-resolved wet area | {periods.pe_cell_resolved_km3_year['1993-2002']:.2f} | {periods.pe_cell_resolved_km3_year['2018-2024']:.2f} | {d.pe_cell_resolved_km3_year:+.2f} |
| Difference | {periods.pe_difference_km3_year['1993-2002']:+.2f} | {periods.pe_difference_km3_year['2018-2024']:+.2f} | {d.pe_difference_km3_year:+.2f} |

The residual change would move by {d.residual_shift_from_pe_km3_year:+.2f} km³/yr (from +34.89).

ERA5 P−E depth, cm/yr: north of {NORTH}° N {early.north_depth_cm_year:.1f} (1993–2002) and {late.north_depth_cm_year:.1f} (2018–2024); Middle and Southern Caspian {early.middle_south_depth_cm_year:.1f} and {late.middle_south_depth_cm_year:.1f}. Mean wet area north of {NORTH}° N: {early.north_wet_area_km2:,.0f} and {late.north_wet_area_km2:,.0f} km² (total {early.wet_area_km2:,.0f} and {late.wet_area_km2:,.0f} km²).

Limits: ERA5 uses a static land–sea mask, so cells on the exposed shelf still carry ERA5's own surface fluxes; coastal cells centred outside the polygon hold {pe.wet_area_in_cells_centred_outside_km2.mean():,.0f} km² of wet area on average and may carry land-type fluxes. GEBCO elevations are applied to DAHITI levels without offset, as in v6.

## 2. Storage-change phase

v6 differences volumes at calendar-month mean levels, i.e. from mid-month to mid-month. Here end-of-month levels are the mean of consecutive months (January 2025 is used for the end of December 2024), converted with the same GEBCO curve.

| Storage rate, km³/yr | 1993–2002 | 2018–2024 | Change |
|---|---:|---:|---:|
| Mid-month (curve) | {periods.storage_mid_month_curve_km3_year['1993-2002']:.2f} | {periods.storage_mid_month_curve_km3_year['2018-2024']:.2f} | {d.storage_mid_month_curve_km3_year:+.2f} |
| End-of-month | {periods.storage_end_of_month_km3_year['1993-2002']:.2f} | {periods.storage_end_of_month_km3_year['2018-2024']:.2f} | {d.storage_end_of_month_km3_year:+.2f} |
| Difference | {periods.storage_phase_difference_km3_year['1993-2002']:+.2f} | {periods.storage_phase_difference_km3_year['2018-2024']:+.2f} | {d.storage_phase_difference_km3_year:+.2f} |

The curve interpolation reproduces the v6 storage change within {(storage.mid_month_curve_km3 - storage.primary_km3).abs().max():.2f} km³/month (v6 change {d.storage_primary_km3_year:+.2f}). The mean monthly end-minus-mid difference ranges from {seasonal.min():+.2f} to {seasonal.max():+.2f} km³/month over the calendar year; this is the seasonal phase component carried by the monthly residual.
"""
    (out / "REPORT.md").write_text(report)
    check_manifest(BASELINE)
    if any(b.sha(ROOT / path) != digest for path, digest in inputs.items()):
        raise AssertionError("Input changed during diagnostic")
    audit = {"date": "2026-11-07", "input_sha256": inputs,
             "protected_v6_input_count": len(protected["input_sha256"]),
             "protected_v6_output_count": len(protected["output_sha256"]),
             "protected_v6_verified_before_and_after": True, "budget_changed": False,
             "output_sha256": {p.name: b.sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()

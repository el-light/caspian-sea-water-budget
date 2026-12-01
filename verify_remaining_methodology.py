#!/usr/bin/env python3
"""Independent arithmetic checks; no imports from the analysis modules.

Standard-library arithmetic plus netCDF4 only for independent native-file reads.
"""
import calendar
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/remaining_methodology_review"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def near(actual, expected, tolerance=1e-7):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance):
        raise AssertionError((actual, expected, tolerance))


def epoch(rows, column, first, last):
    years = {year: {} for year in range(first, last+1)}
    for r in rows:
        year, month = map(int, r["date"].split("-")[:2])
        if year in years:
            if month in years[year] or r[column] == "":
                raise AssertionError("Duplicate or missing monthly value")
            years[year][month] = float(r[column])
    if any(set(v) != set(range(1, 13)) for v in years.values()):
        raise AssertionError("Incomplete epoch")
    return st.mean(math.fsum(v.values()) for v in years.values())


def verify_native_ncep(rows, cells):
    from netCDF4 import Dataset, num2date
    dates = {"1993-01-01", "1999-02-01", "2000-02-01", "2002-12-01",
             "2018-01-01", "2020-02-01", "2025-12-01"}
    count = 0
    for filename, variable, field in (("prate.sfc.mon.mean.nc", "prate", "precip_kg_m2_s"),
                                      ("lhtfl.sfc.mon.mean.nc", "lhtfl", "latent_heat_w_m2")):
        with Dataset(ROOT / "data/ncep" / filename) as ds:
            times = num2date(ds["time"][:], ds["time"].units)
            t_lookup = {f"{t.year:04d}-{t.month:02d}-01": i for i, t in enumerate(times)}
            lat, lon = list(map(float, ds["lat"][:])), list(map(float, ds["lon"][:]))
            for r in rows:
                if r["date"] not in dates:
                    continue
                grid = ds[variable][t_lookup[r["date"]], :, :]
                for mode in ("polygon", "native_water"):
                    selected = [c for c in cells if mode == "polygon" or int(c["native_land"]) == 0]
                    terms, weights = [], []
                    for c in selected:
                        i = min(range(len(lat)), key=lambda j: abs(lat[j]-float(c["latitude"])))
                        j = min(range(len(lon)), key=lambda k: abs(lon[k]-float(c["longitude"])))
                        near(lat[i], c["latitude"], 1e-7)
                        near(lon[j], c["longitude"], 1e-7)
                        w = float(c["overlap_area_km2"])
                        weights.append(w)
                        terms.append(float(grid[i, j])*w)
                    expected = math.fsum(terms)/math.fsum(weights)
                    near(r[f"{mode}_{field}"], expected, 1e-8 if variable == "lhtfl" else 1e-14)
                    count += 1
    if count != 28:
        raise AssertionError(count)
    return count


def main():
    audit = json.loads((OUT / "audit.json").read_text())
    for key in ("protected_sha256", "input_sha256", "code_sha256"):
        for name, expected in audit[key].items():
            if sha(ROOT / name) != expected:
                raise AssertionError(f"Changed file: {name}")
    for name, expected in audit["output_sha256"].items():
        if sha(OUT / name) != expected:
            raise AssertionError(f"Changed output: {name}")
    source = read(ROOT / "output/caspian_master_monthly_dataset.csv")
    source_by_date = {r["date"]: r for r in source}
    targets = read(OUT / "nonvolga_target_audit_monthly.csv")
    both = 0
    for r in targets:
        a, b = r["shahrud_km3_month"], r["qezel_owzan_km3_month"]
        if a and b:
            near(r["sefirdrud_complete_target"], float(a)+float(b))
            both += 1
        elif r["sefirdrud_complete_target"]:
            raise AssertionError("Incomplete tributary sum reported")
        if r["ural_kushum_km3_month"]:
            near(r["ural_fixed_station_target"], r["ural_kushum_km3_month"])
        elif r["ural_fixed_station_target"]:
            raise AssertionError("Other gauge filled Kushum")
        if any(r[c] for c in ("sefirdrud_corrected_prediction", "corrected_full_river_inflow", "corrected_full_residual")):
            raise AssertionError("Missing basin hidden in a full total")
    near(both, 11)
    # Independently fit the fixed-site target without numpy/polyfit.
    pair = [r for r in source if r["runoff_ural_with_region_km3_proxy"] and r["grdc_ural_kushum_km3_month"]]
    fit = st.linear_regression([float(r["runoff_ural_with_region_km3_proxy"]) for r in pair],
                               [float(r["grdc_ural_kushum_km3_month"]) for r in pair])
    exported_fit = next(r for r in read(OUT / "corrected_target_calibration.csv") if r["basin"] == "ural")
    near(exported_fit["slope"], fit.slope, 1e-11)
    near(exported_fit["intercept"], fit.intercept, 1e-11)
    near(exported_fit["n"], len(pair))
    checked_predictions = 0
    for r in targets:
        raw = source_by_date[r["date"]]["runoff_ural_with_region_km3_proxy"]
        if raw:
            near(r["ural_fixed_station_prediction"], max(0., fit.intercept+fit.slope*float(raw)))
            checked_predictions += 1
        elif r["ural_fixed_station_prediction"]:
            raise AssertionError("Missing runoff filled")
    for r in read(OUT / "ural_target_sensitivity.csv"):
        column = "ural_original_prediction" if r["case"] == "original_spliced_ural" else "ural_fixed_station_prediction"
        base, recent = epoch(targets, column, 1993, 2002), epoch(targets, column, 2018, 2025)
        near(r["baseline_km3_year"], base)
        near(r["recent_km3_year"], recent)
        near(r["change_km3_year"], recent-base)
    atmosphere = read(OUT / "atmospheric_paired_monthly.csv")
    if len(atmosphere) != 396:
        raise AssertionError("Unmatched comparison period")
    for r in atmosphere:
        year, month = map(int, r["date"].split("-")[:2])
        factor = calendar.monthrange(year, month)[1]*86400*.1
        near(r["era5_pe_cm"], source_by_date[r["date"]]["pe_sea_cm"])
        near(r["caspian_area_km2"], source_by_date[r["date"]]["caspian_area_km2"], 1e-6)
        for mode in ("polygon", "native_water"):
            p = float(r[f"{mode}_precip_kg_m2_s"])*factor
            e = float(r[f"{mode}_latent_heat_w_m2"])/2.5e6*factor
            near(r[f"{mode}_p_cm"], p)
            near(r[f"{mode}_e_loss_cm"], e)
            near(r[f"{mode}_pe_cm"], p-e)
        for series in ("era5_pe_cm", "polygon_pe_cm", "native_water_pe_cm"):
            for basis in ("fixed_area", "dynamic_area"):
                area = 376864. if basis == "fixed_area" else float(r["caspian_area_km2"])
                near(r[f"{series}_{basis}_km3_month"], float(r[series])*area/1e5)
    for r in read(OUT / "atmospheric_epoch_changes.csv"):
        column = f"{r['series']}_{r['area_basis']}_km3_month"
        base, recent = epoch(atmosphere, column, 1993, 2002), epoch(atmosphere, column, 2018, 2025)
        near(r["baseline_km3_year"], base)
        near(r["recent_km3_year"], recent)
        near(r["change_km3_year"], recent-base)
    cells = read(OUT / "ncep_native_cell_support.csv")
    total = math.fsum(float(c["overlap_area_km2"]) for c in cells)
    land = math.fsum(float(c["overlap_area_km2"]) for c in cells if int(c["native_land"]) == 1)
    near(audit["ncep_spatial_support"]["native_land_overlap_fraction"], land/total, 1e-10)
    near(audit["ncep_spatial_support"]["cell_intersection_area_sum_km2"], total, 1e-5)
    # Intersecting in geographic coordinates adds boundary vertices before the
    # nonlinear equal-area transform. The ~0.000030 km² partition discrepancy
    # is geometric interpolation, not a missing coastal cell (tolerance .01 km²).
    near(audit["ncep_spatial_support"]["polygon_area_km2"], total, .01)
    native_checks = verify_native_ncep(atmosphere, cells)
    # Count valid blocks from integer calendar months, independently of pandas.
    months = [12*int(r["date"][:4])+int(r["date"][5:7]) for r in source
              if r["volga_discharge_km3_month"] and r["runoff_volga_km3_proxy"]]
    for r in read(OUT / "bootstrap_block_sensitivity.csv"):
        length = int(r["block_months"])
        valid = sum(months[i+length-1]-months[i] == length-1 for i in range(len(months)-length+1))
        near(r["valid_calendar_block_starts"], valid)
        near(r["excluded_gap_crossing_starts"], len(months)-length+1-valid)
        # Inputs are rounded to 0.01 in the legacy-style bootstrap export.
        near(r["ci95_low"], float(r["delta_point_km3_yr"])-1.96*float(r["combined_se"]), .025)
        near(r["ci95_high"], float(r["delta_point_km3_yr"])+1.96*float(r["combined_se"]), .025)
    print(f"Verified {len(targets)} target months, {checked_predictions} Ural predictions, "
          f"396 atmospheric months, 6 epoch contrasts, {native_checks} independent native-field means, "
          "calendar block counts, and all protected/input/code/output hashes.")


if __name__ == "__main__":
    main()

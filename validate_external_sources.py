from __future__ import annotations

from pathlib import Path

import pandas as pd
import re


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)
VALIDATION_PATH = OUT_DIR / "external_source_validation.csv"

DATE_COLS = ("date", "time", "month", "datetime")


def find_existing(patterns: list[str]) -> Path | None:
    for pattern in patterns:
        matches = sorted(ROOT.glob(pattern))
        if matches:
            return matches[0]
    return None


def load_columns(path: Path) -> list[str]:
    df = pd.read_csv(path, nrows=5)
    return list(df.columns)


def has_date_column(cols: list[str]) -> bool:
    return any(c in cols for c in DATE_COLS)


def validate_groups(cols: list[str], groups: dict[str, tuple[str, ...]]) -> tuple[list[str], list[str]]:
    missing = []
    matched = []
    colset = set(cols)
    for label, accepted in groups.items():
        found = next((c for c in accepted if c in colset), None)
        if found is None:
            missing.append(f"{label}: one of {accepted}")
        else:
            matched.append(f"{label}={found}")
    return missing, matched


def basin_key_from_path(path: Path) -> str:
    key = re.sub(r"[^0-9a-zA-Z]+", "_", path.stem).strip("_").lower()
    return key or "basin"


def additional_era5_basin_keys() -> list[str]:
    specs: list[tuple[str, Path]] = []
    for key, path in {
        "kura": ROOT / "data" / "basins" / "kura_basin.shp",
        "ural": ROOT / "data" / "basins" / "ural_basin.shp",
    }.items():
        if path.exists():
            specs.append((key, path))

    for path in sorted((ROOT / "data" / "other_basins").glob("*.shp")):
        specs.append((basin_key_from_path(path), path))

    keys: list[str] = []
    seen: set[str] = set()
    for key, _ in specs:
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
    return keys


def era5_land_groups_for_basin(key: str) -> dict[str, tuple[str, ...]]:
    return {
        f"precipitation_{key}": (f"p_{key}_cm",),
        f"evaporation_{key}": (f"e_{key}_cm",),
        f"temperature_{key}": (f"t2m_{key}_c",),
        f"snow_{key}": (f"snow_depth_{key}_m",),
        f"runoff_or_parts_{key}": (
            f"runoff_{key}_mm",
            f"surface_runoff_{key}_mm",
            f"subsurface_runoff_{key}_mm",
        ),
        f"soil_l1_{key}": (f"soil_moisture_{key}_l1",),
        f"soil_l2_{key}": (f"soil_moisture_{key}_l2",),
        f"soil_l3_{key}": (f"soil_moisture_{key}_l3",),
        f"soil_l4_{key}": (f"soil_moisture_{key}_l4",),
    }


def main():
    specs = [
        {
            "source": "altimetry",
            "patterns": ["data/altimetry/caspian_level_monthly.csv"],
            "groups": {"target": ("caspian_level_cm",)},
            "notes": "Primary sea-level target.",
        },
        {
            "source": "era5_caspian",
            "patterns": ["data/era5/caspian_era5_monthly.csv"],
            "groups": {
                "precipitation": ("p_sea_cm", "total_precipitation_cm", "precipitation_cm"),
                "evaporation": ("e_sea_cm", "evaporation_cm"),
                "temperature": ("t2m_sea_c", "t2m_c"),
                "sst": ("sst_sea_c", "sst_c"),
                "u_wind": ("u10_sea_ms", "u10_ms"),
                "v_wind": ("v10_sea_ms", "v10_ms"),
            },
            "notes": "Monthly area-mean ERA5 over the Caspian Sea.",
        },
        {
            "source": "era5_volga",
            "patterns": ["data/era5/volga_era5_land_monthly.csv"],
            "groups": {
                "precipitation": ("p_volga_cm", "total_precipitation_cm", "precipitation_cm"),
                "evaporation": ("e_volga_cm", "evaporation_cm"),
                "temperature": ("t2m_volga_c", "t2m_c"),
                "snow": ("snow_depth_volga_m", "snow_depth_m"),
                "runoff_or_parts": (
                    "runoff_volga_mm",
                    "runoff_mm",
                    "surface_runoff_volga_mm",
                    "subsurface_runoff_volga_mm",
                    "surface_runoff_mm",
                    "subsurface_runoff_mm",
                ),
                "soil_l1": ("soil_moisture_volga_l1", "soil_moisture_l1"),
                "soil_l2": ("soil_moisture_volga_l2", "soil_moisture_l2"),
                "soil_l3": ("soil_moisture_volga_l3", "soil_moisture_l3"),
                "soil_l4": ("soil_moisture_volga_l4", "soil_moisture_l4"),
            },
            "notes": "Monthly area-mean ERA5-Land over the Volga basin.",
        },
        {
            "source": "era5_other_basins",
            "patterns": ["data/era5/other_basins_era5_land_monthly.csv"],
            "groups": {
                label: accepted
                for key in additional_era5_basin_keys()
                for label, accepted in era5_land_groups_for_basin(key).items()
            },
            "notes": "Monthly area-mean ERA5-Land over the additional Caspian river basins.",
        },
        {
            "source": "climate_indices",
            "patterns": ["data/climate_indices/noaa_indices_monthly.csv", "data/climate_indices/climate_indices_monthly.csv"],
            "groups": {
                "nao": ("nao", "nao_index"),
                "enso_nino34": ("enso_nino34", "nino34", "nino3_4", "nino3.4", "enso"),
                "amo": ("amo", "amo_index"),
                "eawr": ("eawr", "eawr_index"),
                "scand": ("scand", "scand_index"),
            },
            "notes": "Monthly large-scale climate indices.",
        },
        {
            "source": "discharge",
            "patterns": ["data/discharge/volga_discharge_monthly.csv"],
            "groups": {"discharge": ("volga_discharge_m3s",)},
            "notes": "Observed Volga discharge.",
        },
        {
            "source": "gldas_volga",
            "patterns": ["data/gldas/gldas_volga_monthly.csv"],
            "groups": {
                "soil_moisture": (
                    "gldas_volga_soil_moisture_total_mm",
                    "RootMoist_inst",
                    "SoilMoi0_10cm_inst",
                ),
                "snow": ("gldas_volga_swe_mm", "SWE_inst", "SnowDepth_inst"),
                "runoff": ("gldas_volga_runoff_mm_month", "Qs_acc", "Qsb_acc"),
            },
            "notes": "Optional GLDAS validation layer; raw and standardized columns are accepted.",
        },
        {
            "source": "gldas_volga_standardized",
            "patterns": ["output/source_layers/gldas_volga_standardized_monthly.csv"],
            "groups": {
                "rain": ("gldas_volga_rain_mm_month",),
                "snow": ("gldas_volga_snow_mm_month", "gldas_volga_swe_mm"),
                "evap": ("gldas_volga_evap_mm_month",),
                "runoff": ("gldas_volga_runoff_mm_month",),
                "soil_moisture": ("gldas_volga_soil_moisture_total_mm",),
            },
            "notes": "Pipeline-standard GLDAS Volga monthly layer.",
        },
        {
            "source": "gebco_hypsometry",
            "patterns": ["output/source_layers/gebco_caspian_hypsometry_monthly.csv"],
            "groups": {
                "area": ("caspian_area_km2",),
                "volume": ("caspian_volume_km3",),
                "storage_change": ("caspian_storage_change_km3",),
                "level_to_volume": ("level_to_volume_km3_per_cm",),
            },
            "notes": "GEBCO-derived level-area-volume conversion layer.",
        },
        {
            "source": "grdc_caspian_targets",
            "patterns": ["output/source_layers/grdc_caspian_target_stations_monthly.csv"],
            "groups": {
                "volga": ("grdc_volga_volgograd_km3_month",),
                "kura_aras": ("grdc_kura_aras_surra_km3_month",),
                "ural": ("grdc_ural_best_km3_month", "grdc_ural_kushum_km3_month"),
                "nonvolga_partial": ("grdc_nonvolga_observed_total_partial_km3_month",),
            },
            "notes": "Observed GRDC target stations, with partial non-Volga coverage.",
        },
        {
            "source": "aquastat_caspian_countries",
            "patterns": ["output/source_layers/aquastat_caspian_countries_monthly.csv"],
            "groups": {
                "total_withdrawal": ("aquastat_caspian_countries_total_water_withdrawal_km3_year",),
                "irrigation": ("aquastat_caspian_countries_irrigation_area_1000ha",),
                "proxy_flag": ("aquastat_country_level_proxy_flag",),
            },
            "notes": "AQUASTAT annual country-level water-use features repeated monthly.",
        },
        {
            "source": "gdw_grand_reservoirs",
            "patterns": ["output/source_layers/gdw_grand_reservoir_features_monthly.csv"],
            "groups": {
                "dam_count": ("reservoir_caspian_basin_dam_count_total",),
                "capacity": ("reservoir_caspian_basin_capacity_km3_total",),
                "cumulative_capacity": ("reservoir_caspian_basin_capacity_km3_cumulative",),
            },
            "notes": "GDW/GRanD reservoir and dam features intersected with Caspian basin polygons.",
        },
    ]

    rows = []
    for spec in specs:
        path = find_existing(spec["patterns"])
        if path is None:
            rows.append(
                {
                    "source": spec["source"],
                    "status": "missing",
                    "path": "|".join(spec["patterns"]),
                    "date_column": "",
                    "matched_columns": "",
                    "missing_requirements": "file not found",
                    "notes": spec["notes"],
                }
            )
            continue

        try:
            cols = load_columns(path)
            missing, matched = validate_groups(cols, spec["groups"])
            date_ok = has_date_column(cols)
            status = "ok" if date_ok and not missing else "invalid"
            rows.append(
                {
                    "source": spec["source"],
                    "status": status,
                    "path": str(path.relative_to(ROOT)),
                    "date_column": next((c for c in DATE_COLS if c in cols), ""),
                    "matched_columns": "|".join(matched),
                    "missing_requirements": "" if date_ok and not missing else "; ".join(
                        (["one of ('date','time','month','datetime')"] if not date_ok else []) + missing
                    ),
                    "notes": spec["notes"],
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "source": spec["source"],
                    "status": "error",
                    "path": str(path.relative_to(ROOT)),
                    "date_column": "",
                    "matched_columns": "",
                    "missing_requirements": f"error={exc}",
                    "notes": spec["notes"],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(VALIDATION_PATH, index=False)
    print(f"Saved validation report: {VALIDATION_PATH}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

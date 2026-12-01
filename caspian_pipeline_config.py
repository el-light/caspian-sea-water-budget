from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output"
SOURCE_LAYER_DIR = OUT_DIR / "source_layers"
ARTICLE_FIGURE_DIR = OUT_DIR / "article_figures"
DIAGNOSTIC_DIR = OUT_DIR / "diagnostics"
COMPONENT_ANALYSIS_DIR = OUT_DIR / "component_analysis"


MASTER_DATASET_PATH = OUT_DIR / "caspian_master_monthly_dataset.csv"
ATTRIBUTION_DATASET_PATH = OUT_DIR / "caspian_attribution_dataset.csv"
GRACE_ML_DATASET_PATH = OUT_DIR / "caspian_grace_ml_dataset.csv"
PIPELINE_MANIFEST_PATH = OUT_DIR / "caspian_pipeline_manifest.csv"
PIPELINE_QC_PATH = OUT_DIR / "caspian_pipeline_qc_report.csv"
MISSINGNESS_REPORT_PATH = OUT_DIR / "caspian_missingness_report.csv"
PERIOD_ATTRIBUTION_PATH = OUT_DIR / "caspian_period_attribution.csv"
RUNOFF_CALIBRATION_PATH = OUT_DIR / "caspian_runoff_proxy_calibration.csv"


MASTER_START = "1979-01-01"
MASTER_END = "2026-03-01"
ATTRIBUTION_START = "1992-12-01"
ATTRIBUTION_END = "2026-02-01"
GRACE_START = "2002-04-01"
GRACE_END = "2025-05-01"

LAG_MONTHS = (1, 3, 6, 12)
ROLL_WINDOWS = (3, 6, 12, 24)


@dataclass(frozen=True)
class BasinSpec:
    key: str
    label: str
    path: Path
    include_in_balance: bool = True


@dataclass(frozen=True)
class GrdcStationSpec:
    key: str
    grdc_id: int
    label: str
    river_group: str
    quality: str
    balance_role: str


BASINS: tuple[BasinSpec, ...] = (
    BasinSpec("volga", "Volga", DATA_DIR / "volga" / "volgashp.shp"),
    BasinSpec("kura", "Kura", DATA_DIR / "basins" / "kura_basin.shp", include_in_balance=False),
    BasinSpec("ural", "Ural", DATA_DIR / "basins" / "ural_basin.shp", include_in_balance=False),
    BasinSpec("atrek", "Atrek", DATA_DIR / "other_basins" / "Atrek.shp"),
    BasinSpec("emba", "Emba", DATA_DIR / "other_basins" / "Emba.shp"),
    BasinSpec("kura_araks", "Kura/Aras", DATA_DIR / "other_basins" / "Kura_araks.shp"),
    BasinSpec("sefirdroor", "Sefidrud", DATA_DIR / "other_basins" / "Sefirdroor.shp"),
    BasinSpec("sulak", "Sulak", DATA_DIR / "other_basins" / "Sulak.shp"),
    BasinSpec("terek", "Terek", DATA_DIR / "other_basins" / "Terek.shp"),
    BasinSpec("ural_with_region", "Ural with region", DATA_DIR / "other_basins" / "Ural_With_Region.shp"),
)

BALANCE_BASIN_KEYS = (
    "volga",
    "kura_araks",
    "ural_with_region",
    "terek",
    "sulak",
    "sefirdroor",
    "atrek",
    "emba",
)

GRDC_STATIONS: tuple[GrdcStationSpec, ...] = (
    GrdcStationSpec("volga_volgograd", 6977100, "Volga / Volgograd Power Plant", "Volga", "primary", "direct"),
    GrdcStationSpec("kura_aras_surra", 6590700, "Kura River / Surra", "Kura/Aras", "good", "direct"),
    GrdcStationSpec("ural_kushum", 2319200, "Ural / Kushum", "Ural", "partial_historical", "support"),
    GrdcStationSpec("ural_orenburg", 2919100, "Ural / Orenburg", "Ural", "partial_upstream", "support"),
    GrdcStationSpec("terek_vladikavkaz", 6984500, "Terek / Vladikavkaz", "Terek", "partial_upstream", "support"),
    GrdcStationSpec(
        "sulak_kazikumukhskoye_koysu",
        6984700,
        "Kazikumukhskoye Koysu / Guerguebil",
        "Sulak",
        "partial_tributary",
        "support",
    ),
    GrdcStationSpec("sefirdrud_shahrud_looshan", 2421400, "Shahrud / Looshan", "Sefidrud", "component", "support"),
    GrdcStationSpec("sefirdrud_qezel_owzan_gilvan", 2421450, "Qezel Owzan / Gilvan", "Sefidrud", "component", "support"),
)

ATTRIBUTION_PERIODS = (
    ("1993-2002", "1993-01-01", "2002-12-01"),
    ("2003-2010", "2003-01-01", "2010-12-01"),
    ("2011-2017", "2011-01-01", "2017-12-01"),
    ("2018-2025", "2018-01-01", "2025-12-01"),
)

CASPIAN_COUNTRIES = (
    "Armenia",
    "Azerbaijan",
    "Georgia",
    "Iran (Islamic Republic of)",
    "Kazakhstan",
    "Russian Federation",
    "Turkmenistan",
    "Türkiye",
)

PATHS = {
    "altimetry": DATA_DIR / "altimetry" / "caspian_level_monthly.csv",
    "caspian_polygon": DATA_DIR / "CaspianSea.gpkg",
    "gebco": DATA_DIR / "bathymetry" / "gebco_caspian_2026.nc",
    "era5_caspian": DATA_DIR / "era5" / "caspian_era5_monthly.csv",
    "era5_volga": DATA_DIR / "era5" / "volga_era5_land_monthly.csv",
    "era5_other_basins": DATA_DIR / "era5" / "other_basins_era5_land_monthly.csv",
    "gldas_volga": DATA_DIR / "gldas" / "gldas_volga_monthly.csv",
    "climate_indices": DATA_DIR / "climate_indices" / "noaa_indices_monthly.csv",
    "volga_discharge": DATA_DIR / "discharge" / "volga_discharge_monthly.csv",
    "grdc_large": DATA_DIR / "discharge" / "grdc_caspian_rivers_monthly" / "grdc_large_region_monthly.nc",
    "grdc_inventory": DATA_DIR / "discharge" / "grdc_caspian_rivers_monthly" / "grdc_large_region_station_inventory.csv",
    "aquastat": DATA_DIR / "human_water_use" / "aquastat" / "aquastat_caspian_water_use_filtered.csv",
    "gdw_barriers": DATA_DIR / "reservoirs" / "gdw" / "GDW_v1_0_shp" / "GDW_barriers_v1_0.shp",
    "gdw_reservoirs": DATA_DIR / "reservoirs" / "gdw" / "GDW_v1_0_shp" / "GDW_reservoirs_v1_0.shp",
    "legacy_ml": OUT_DIR / "final_forecast_dataset_current.csv",
    "legacy_base": OUT_DIR / "ml_dataset_grace_watergap_glws.csv",
}


def ensure_output_dirs() -> None:
    for path in (OUT_DIR, SOURCE_LAYER_DIR, ARTICLE_FIGURE_DIR, DIAGNOSTIC_DIR, COMPONENT_ANALYSIS_DIR):
        path.mkdir(parents=True, exist_ok=True)

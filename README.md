# Caspian Sea water budget, 1993–2024

Code for a monthly diagnostic water budget of the Caspian Sea: storage change from satellite altimetry and GEBCO_2026 hypsometry, over-sea precipitation minus evaporation from ERA5 (with MERRA-2, GPCP and NCEP/NCAR alternatives), and river inflow from a published Volga composite and gauge-calibrated ERA5-Land runoff for the other rivers. The budget is compared between 1993–2002 and 2018–2024 across 30,240 combinations of alternative sources and methods.

The repository contains code only. No input data or results are included.

## Environment

```bash
conda env create -f environment.yml   # environment "ds", Python 3.11
```

## Input data

Inputs are expected under `data/` (paths in `caspian_pipeline_config.py`). They must be obtained from their providers under their own terms:

| Data | Source |
|---|---|
| Sea level | DAHITI (DGFI-TUM; registration); NASA G-REALM; C3S Lake Water Level |
| Bathymetry and sea mask | GEBCO_2026 grid; HydroLAKES v1.0 |
| Basins | HydroBASINS |
| Atmosphere and land runoff | ERA5 and ERA5-Land monthly means (Copernicus CDS); MERRA-2 and GPCP v3.3 (NASA Earthdata); NCEP/NCAR reanalysis (NOAA PSL) |
| River discharge | GRDC station data (request from GRDC; not redistributable); Kazhydromet hydrological yearbooks (Ural); Hydrochemical Institute yearbooks (Volgograd, Kargalinsky); Dagestanstat (2019) |
| Published Volga series | Lahijani et al. (2023); Ginzburg et al. (2025); Popov and Pavlova (2025) |
| Storage cross-check | GRACE/GRACE-FO JPL RL06.3M mascons |

Some download helpers are in `fetch_*.py`; NASA Earthdata access needs a login in `~/.netrc`.

## Main scripts

| Step | Script |
|---|---|
| Monthly master dataset | `build_caspian_optimized_pipeline.py` |
| ERA5-Land accumulated-variable fix (Sep 2022–Feb 2024) | `docs/era5_land_correction/rebuild_20261025.py` |
| Altimetry, hypsometry and GRACE checks; trends | `methodology_enhancements.py` |
| Post-2010 Volga check; Volga alternatives; NCEP comparison | `validate_volga_post2010.py`, `experiment_volga_alternatives.py`, `review_volga_robustness.py`, `review_remaining_methodology.py` |
| Water budget, alternatives and uncertainty | `docs/budget_revision/rebuild_v6.py`, then `docs/budget_revision/rebuild_v7.py` (calendar-aligned storage) |
| Change points, windows, source composition | `docs/budget_revision/secondary_analyses_v6.py` |
| Independent checks | `docs/budget_revision/verify_v6.py`, `verify_v7.py`, `verify_secondary_v6.py`, `audit_v7_20261108.py` |
| Diagnostics | `pe_shelf_phase_diagnostic.py`, `diagnose_domain_coverage.py`, `ural_lag_diagnostic.py`, `pe_seaice_pettitt.py`, `review_v4_checks.py` (in `docs/budget_revision/`) |
| Figures | `make_caspian_article_figures.py`, `docs/budget_revision/make_study_area_map.py`, `relabel_v6_figures.py` |

Each script's docstring gives its command. Runs record the SHA-256 of their inputs and outputs in `audit.json`.

## Tests

```bash
python -B -m unittest discover -s tests -q
```

Tests of the statistical helpers run without data; tests of pipeline outputs are skipped or fail until the inputs have been obtained and the pipeline run.

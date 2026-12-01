"""Checks on isolated spatial-coverage/runoff diagnostic and print-size map."""
import json
from pathlib import Path
import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from docs.budget_revision import rebuild as b
from docs.budget_revision import diagnose_domain_coverage as d

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/domain_coverage_20261107"
MAP = ROOT / "output/study_area_map_20261107_print"


def read(name):
    return json.loads((OUT / name).read_text())


class CoverageGeometryTests(unittest.TestCase):
    def test_exact_eight_original_domains_checked_against_source(self):
        data = read("geographic_accounting.json")
        self.assertEqual(len(data["domain_rows"]), 8)
        self.assertTrue(all(r["source_geometry_difference_km2"] < 0.1 for r in data["domain_rows"]))
        self.assertTrue(data["reporting_region_is_not_wholly_surface_connected"])

    def test_categories_disjoint_and_kbg_excluded(self):
        units = pd.DataFrame(read("hydrobasins_units.json"))
        self.assertEqual(len(units), 431)
        self.assertFalse(units.HYBAS_ID.duplicated().any())
        potential = units.loc[units.category.eq("outside_potential_coastal")]
        self.assertEqual(len(potential), 46)
        self.assertTrue(potential.ENDO.eq(0).all())
        self.assertTrue(potential.MAIN_BAS.ne(d.KBG_MAIN_BAS).all())
        self.assertFalse(potential.inside_eight_domains.any())
        self.assertTrue(units.loc[units.category.eq("outside_disconnected")].ENDO.ne(0).all())
        np.testing.assert_allclose(read("geographic_accounting.json")["kbg_pour_point_lon_lat"],
                                   [52.91875, 41.0479166666667], atol=1e-9)

    def test_geojson_area_and_regional_partition(self):
        frame = gpd.read_file(OUT / "omitted_coastal_regions.geojson").set_index("region")
        areas = frame.to_crs(6933).area / 1e6
        self.assertAlmostEqual(sum(areas.loc[k] for k in d.REGIONS), areas.loc["all_potential_coastal"], 5)
        self.assertAlmostEqual(areas.loc["all_potential_coastal"], 308109.251280457, 5)
        saved = {r["region"]: r for r in read("grid_coverage.json")}
        for k, a in areas.items():
            self.assertAlmostEqual(a, saved[k]["area_km2"], 5)
            self.assertGreater(saved[k]["finite_grid_area_fraction"], 0.999999)
            self.assertLessEqual(saved[k]["finite_grid_area_fraction"], 1)

    def test_fractional_grid_weights_partition_a_synthetic_polygon(self):
        geometry = box(49.96, 39.96, 50.07, 40.07)
        lon = np.array([49.9, 50.0, 50.1, 50.2])
        lat = np.array([40.2, 40.1, 40.0, 39.9])
        weights, centre = d.fractional_weights(geometry, lon, lat)
        self.assertAlmostEqual(weights.sum(), d.area_km2(geometry), 5)
        self.assertGreater((weights > 0).sum(), centre.sum())
        self.assertTrue((weights >= 0).all())


class CoverageRunoffTests(unittest.TestCase):
    def test_complete_calendar_and_month_to_year_conservation(self):
        monthly = read("monthly_generated_runoff.json")
        annual = read("annual_generated_runoff.json")
        dates = pd.date_range("1993-01-01", "2024-12-01", freq="MS")
        for region, records in monthly.items():
            frame = pd.DataFrame(records).set_index("date")
            frame.index = pd.to_datetime(frame.index)
            pd.testing.assert_index_equal(frame.index, dates, check_names=False)
            saved = pd.DataFrame(annual[region]).set_index("year")
            calculated = frame.groupby(frame.index.year).sum()
            np.testing.assert_allclose(calculated, saved, atol=1e-10)
            self.assertEqual(len(saved), 32)

    def test_subregion_integrals_sum_to_total(self):
        rows = read("annual_generated_runoff.json")
        total = np.array([r["finite_grid_integral_km3"] for r in rows["all_potential_coastal"]])
        parts = sum(np.array([r["finite_grid_integral_km3"] for r in rows[k]]) for k in d.REGIONS)
        np.testing.assert_allclose(parts, total, atol=1e-10)

    def test_corrected_input_scope_and_epoch_change(self):
        checks = read("checks.json")
        self.assertEqual(checks["months"], 384)
        self.assertEqual(checks["correction_months"], 18)
        self.assertEqual(checks["sro_outside_defect_window_exact_match_months"], 18)
        self.assertEqual(checks["ssro_outside_defect_window_exact_match_months"], 18)
        self.assertFalse(checks["delivery_factor_assumed"])
        self.assertTrue(checks["not_routed_or_calibrated_to_discharge"])
        values = pd.DataFrame(read("monthly_generated_runoff.json")["all_potential_coastal"])
        dates = pd.to_datetime(values.date)
        correction_month = dates.between("2022-09-01", "2024-02-01")
        np.testing.assert_array_equal(values.loc[~correction_month, "finite_grid_integral_km3"],
                                      values.loc[~correction_month, "uncorrected_input_diagnostic_km3"])
        main = next(r for r in read("runoff_summary.json") if r["region"] == "all_potential_coastal"
                    and r["method"] == "finite_grid_integral_km3")
        self.assertAlmostEqual(main["1993-2002"], 25.2018150564, 8)
        self.assertAlmostEqual(main["2018-2024"], 19.4046320199, 8)
        self.assertAlmostEqual(main[b.DELTA], -5.7971830364, 8)

    def test_source_literature_not_mislabelled_as_epoch_validation(self):
        source = read("literature_context.json")
        self.assertEqual(source["source_data_end_year"], 2017)
        self.assertTrue(source["not_a_matched_epoch_contrast"])
        self.assertEqual(len(source["table5_whole_record_rows"]), 11)
        self.assertAlmostEqual(source["table5_non_sefidrud_sum_m3_s"], -23.4, 9)
        self.assertAlmostEqual(source["table5_non_sefidrud_approx_km3_year"], -0.73844784, 9)

    def test_all_new_inputs_and_outputs_match_manifest(self):
        audit = read("audit.json")
        self.assertTrue(audit["v6_unchanged"])
        for name, expected in audit["input_sha256"].items():
            self.assertEqual(b.sha(ROOT / name), expected)
        for name, expected in audit["output_sha256"].items():
            self.assertEqual(b.sha(OUT / name), expected)


class PrintMapTests(unittest.TestCase):
    def test_final_size_and_minimum_font(self):
        audit = json.loads((MAP / "audit.json").read_text())
        self.assertEqual(audit["width_cm"], 16)
        self.assertEqual(audit["height_cm"], 20.6)
        self.assertGreaterEqual(audit["minimum_text_pt_at_160mm"], 8)
        self.assertGreaterEqual(audit["minimum_text_pt_at_159mm"], 7.95)
        self.assertEqual(audit["station_label_overlaps"], [])
        self.assertEqual(audit["station_count"], 9)
        self.assertEqual(audit["domain_count"], 8)

    def test_map_inputs_and_outputs_match_manifest(self):
        audit = json.loads((MAP / "audit.json").read_text())
        for name, expected in audit["input_sha256"].items():
            self.assertEqual(b.sha(ROOT / name), expected)
        for name, expected in audit["output_sha256"].items():
            self.assertEqual(b.sha(MAP / name), expected)


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

import review_volga_robustness as review
from build_caspian_optimized_pipeline import (
    complete_component_sum, gldas_accumulated_runoff_mm_month, standardize_gldas,
    add_inflow_calibrations_and_balance,
)


class RunoffConversionTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"Qs_acc": [1., 1., 1., 1.], "Qsb_acc": [2., 2., 2., 2.]},
                            index=pd.to_datetime(["2000-02-01", "2001-02-01", "2001-04-01", "2001-07-01"]))

    def test_actual_month_lengths_and_leap_year(self):
        got = gldas_accumulated_runoff_mm_month(self.frame())
        np.testing.assert_array_equal(got, [696., 672., 720., 744.])

    def test_missing_component_value_not_partial_total(self):
        f = self.frame()
        f.iloc[0, 0] = np.nan
        self.assertTrue(np.isnan(gldas_accumulated_runoff_mm_month(f).iloc[0]))

    def test_missing_component_column_not_partial_total(self):
        self.assertTrue(gldas_accumulated_runoff_mm_month(self.frame().drop(columns="Qs_acc")).isna().all())

    def test_real_zero_preserved(self):
        f = self.frame() * 0
        np.testing.assert_array_equal(gldas_accumulated_runoff_mm_month(f), np.zeros(4))

    def test_invalid_data_rejected(self):
        for value in [-1., np.inf, "bad"]:
            f = self.frame().astype(object)
            f.iloc[0, 0] = value
            with self.assertRaises(ValueError):
                gldas_accumulated_runoff_mm_month(f)

    def test_duplicate_or_unsorted_months_rejected(self):
        f = self.frame()
        for bad in [f.iloc[::-1], pd.concat([f.iloc[:1], f])]:
            with self.assertRaises(ValueError):
                gldas_accumulated_runoff_mm_month(bad)

    def test_active_pipeline_calls_corrected_conversion(self):
        f = self.frame()
        with patch("build_caspian_optimized_pipeline.read_monthly_csv", return_value=f), \
             patch("build_caspian_optimized_pipeline.write_layer", return_value=review.ROOT / "output/source_layers/test.csv"):
            result = standardize_gldas([])
        np.testing.assert_array_equal(result.gldas_volga_runoff_mm_month, [696., 672., 720., 744.])

    def test_totals_require_each_named_component(self):
        f = pd.DataFrame({"a": [1., 0.], "b": [np.nan, 0.]})
        self.assertTrue(np.isnan(complete_component_sum(f, ["a", "b"]).iloc[0]))
        self.assertEqual(complete_component_sum(f, ["a", "b"]).iloc[1], 0.)
        self.assertTrue(complete_component_sum(f, ["a", "b", "c"]).isna().all())

    def test_soil_total_is_not_partial(self):
        f = self.frame().assign(SoilMoi0_10cm_inst=10.)
        with patch("build_caspian_optimized_pipeline.read_monthly_csv", return_value=f), \
             patch("build_caspian_optimized_pipeline.write_layer", return_value=review.ROOT / "output/source_layers/test.csv"):
            result = standardize_gldas([])
        self.assertTrue(result.gldas_volga_soil_moisture_total_mm.isna().all())

    def test_basin_total_does_not_hide_absent_basin(self):
        f = pd.DataFrame({"runoff_volga_km3_proxy": [1.], "pe_sea_km3": [-1.]},
                         index=pd.to_datetime(["2000-01-01"]))
        result, _ = add_inflow_calibrations_and_balance(f)
        self.assertTrue(result.inflow_volga_km3_best.isna().all())
        self.assertTrue(result.estimated_river_inflow_km3.isna().all())
        self.assertTrue(result.estimated_balance_km3.isna().all())


class RobustnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        years = np.arange(2000, 2026)
        cls.annual = pd.DataFrame({"era5_runoff": 100.+(years-2000)**2,
                                  "gldas_runoff": 150.+2*(years-2000)**2,
                                  "observed": 50.+3*(years-2000)**2}, index=years)
        cls.annual.index.name = "year"

    def test_regression_recovers_known_equation(self):
        m = review.matched_fit(self.annual, "era5_matched", 2000, 2010)
        self.assertAlmostEqual(m["slope"], 3.)
        self.assertAlmostEqual(m["intercept"], -250.)

    def test_future_values_do_not_change_coefficients(self):
        mutated = self.annual.copy()
        mutated.loc[2005:, :] = 99999.
        for source in review.SOURCES:
            self.assertEqual(review.matched_fit(self.annual, source, 2000, 2004),
                             review.matched_fit(mutated, source, 2000, 2004))

    def test_refuse_post2010_training(self):
        with self.assertRaises(ValueError):
            review.matched_fit(self.annual, "gldas_matched", 2000, 2011)

    def test_missing_matched_training_year_rejected(self):
        for f in [self.annual.drop(index=2005), self.annual.assign(gldas_runoff=np.nan)]:
            with self.assertRaises(ValueError):
                review.matched_fit(f, "era5_matched", 2000, 2010)

    def test_range_flags_and_clipping(self):
        m = review.matched_fit(self.annual, "era5_matched", 2000, 2010)
        x = self.annual.copy()
        x.loc[2023, "era5_runoff"] = 0.
        p = review.matched_predict(m, x)
        self.assertEqual(p.loc[2023, "prediction"], 0.)
        self.assertTrue(p.loc[2023, "clipped"])
        self.assertTrue(p.loc[2023, "outside_range"])

    def test_constant_area_scale_cancels_in_calibration(self):
        x = self.annual.copy()
        x.era5_runoff *= 1.1
        m1 = review.matched_fit(self.annual, "era5_matched", 2000, 2010)
        m2 = review.matched_fit(x, "era5_matched", 2000, 2010)
        np.testing.assert_allclose(review.matched_predict(m1, self.annual).prediction,
                                   review.matched_predict(m2, x).prediction, atol=1e-10)

    def test_paired_period_missing_year_not_filled(self):
        obs = pd.Series([10., np.nan, 20., 40.], index=[1990, 1991, 2000, 2001])
        pred = pd.Series([15., 9999., 21., 43.], index=obs.index)
        m = review.paired_change(obs, pred, (1990, 1999), (2000, 2010))
        self.assertEqual(m["baseline_n"], 1)
        self.assertEqual(m["recent_n"], 2)
        self.assertEqual(m["observed_change_km3_year"], 20.)
        self.assertEqual(m["predicted_change_km3_year"], 17.)
        self.assertEqual(m["change_error_km3_year"], -3.)

    def test_unmatched_prediction_rejected(self):
        with self.assertRaises(ValueError):
            review.paired_change(pd.Series([1., 2.], index=[2000, 2010]),
                                 pd.Series([1.], index=[2000]), (2000, 2004), (2005, 2010))

    def test_metrics_independently_checked_on_calendar_years(self):
        m = review.verify_metrics([1990, 1992, 2000], [10., 14., 30.], [9., 13., 29.])
        self.assertAlmostEqual(m["bias_km3_year"], -1.)
        self.assertAlmostEqual(m["trend_difference_km3_year_per_year"], 0.)

    def test_spatial_weights_and_joint_support(self):
        ds = xr.Dataset({"Qs_acc": (("time", "lat", "lon"), [[[1., 2.], [3., 4.]]]),
                         "Qsb_acc": (("time", "lat", "lon"), [[[2., 4.], [6., 8.]]])},
                        coords={"time": [pd.Timestamp("2000-01-01")], "lat": [0., 60.], "lon": [1., 2.]})
        means, coverage, *_ = review.spatial_runoff_means(ds, box(0, -1, 3, 61))
        self.assertAlmostEqual(means[0], (1.+2.+.5*3.+.5*4.)/3.)
        self.assertAlmostEqual(means[1], means[0]*2.)
        self.assertAlmostEqual(coverage, 1.)
        ds.Qs_acc.values[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            review.spatial_runoff_means(ds, box(0, -1, 3, 61))

    def test_native_units_are_verified(self):
        with xr.open_dataset(review.ROOT / "data/gldas/GLDAS_NOAH025_M.A200001.021.nc4") as ds:
            review.validate_native_metadata(ds)
            bad = ds.copy()
            bad.Qs_acc.attrs = {**bad.Qs_acc.attrs, "units": "kg m-2 s-1"}
            with self.assertRaises(ValueError):
                review.validate_native_metadata(bad)

    def test_export_missing_years_never_annualized(self):
        p = review.OUT / "product_annual_predictions.csv"
        if not p.exists():
            self.skipTest("Run review to generate integration outputs")
        annual = pd.read_csv(p).set_index("year")
        self.assertTrue(annual.loc[[2015, 2025], "gldas_matched"].isna().all())
        metrics = pd.read_csv(review.OUT / "product_metrics.csv")
        post = metrics.loc[metrics.evaluation == "2011-2020"]
        self.assertTrue((post.n_years == 9).all())
        self.assertEqual(post.observed_mean_km3_year.nunique(), 1)
        changes = pd.read_csv(review.OUT / "product_epoch_changes.csv")
        self.assertTrue(changes.loc[changes.recent == "2018-2025", "change_km3_year"].isna().all())
        self.assertTrue(changes.loc[changes.recent == "2018-2024", "change_km3_year"].notna().all())

    def test_current_core_unit_and_accounting_integrity(self):
        monthly = pd.read_csv(review.ROOT / "output/caspian_master_monthly_dataset.csv", parse_dates=["date"]).set_index("date")
        checks = review.core_integrity_checks(monthly, review.basin_area_km2(review.POLYGON))
        self.assertEqual(len(checks), 9)
        self.assertTrue(checks.passed.all())


if __name__ == "__main__":
    unittest.main()

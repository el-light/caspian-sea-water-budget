"""Regression and independent arithmetic checks for the qualified source audit."""
import unittest

import numpy as np
import pandas as pd
import statsmodels.api as sm

from docs.volga_validation.review_external_register import (
    annual_volume, build, complete_annual, epoch_mean, paired_metrics,
    row_numbers, slope_summary,
)


class ExternalRegisterArithmeticTests(unittest.TestCase):
    def test_calendar_leap_years_and_units(self):
        self.assertAlmostEqual(annual_volume(1000, 2024), 31.6224)
        self.assertAlmostEqual(annual_volume(1000, 2025), 31.536)
        self.assertAlmostEqual(annual_volume(6450, 2025), 203.4072)

    def test_invalid_annual_input_rejected(self):
        for q, year in [(-1, 2025), (np.inf, 2025), (np.nan, 2025), (10, 2025.5)]:
            with self.assertRaises(ValueError):
                annual_volume(q, year)

    def test_months_are_not_filled_or_annualized(self):
        s = pd.Series(1., index=pd.date_range("2024-01-01", periods=15, freq="MS"))
        self.assertEqual(complete_annual(s).loc[2024], 12.)
        self.assertTrue(np.isnan(complete_annual(s).loc[2025]))
        s.iloc[4] = np.nan
        self.assertTrue(np.isnan(complete_annual(s).loc[2024]))

    def test_duplicate_and_unsorted_months_rejected(self):
        for dates in [["2024-01-01", "2024-01-31"], ["2024-02-01", "2024-01-01"]]:
            with self.assertRaises(ValueError):
                complete_annual(pd.Series([1., 2.], index=pd.to_datetime(dates)))

    def test_invalid_monthly_volumes_rejected(self):
        for value in [-1., np.inf]:
            with self.assertRaises(ValueError):
                complete_annual(pd.Series([value], index=pd.to_datetime(["2024-01-01"])))

    def test_incomplete_epoch_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            epoch_mean(pd.Series([1., 2.], index=[2018, 2020]), 2018, 2020)

    def test_source_table_row_must_be_unambiguous(self):
        text = "intro\nТаблица 7.2\nНижний бьеф\n7880\n6450\n"
        self.assertEqual(row_numbers(text, "Нижний бьеф", 2), [7880., 6450.])
        with self.assertRaises(ValueError):
            row_numbers(text + "Нижний бьеф\n", "Нижний бьеф", 2)
        with self.assertRaises(ValueError):
            row_numbers(text, "Нижний бьеф", 3)

    def test_pairing_bias_rmse_and_trend(self):
        years = [2011, 2014, 2020, 2025]
        obs = pd.Series([210., 216., 228., 238.], index=years)
        pred = obs + np.array([1., 4., 10., 15.])
        result = paired_metrics(obs.iloc[::-1], pred, "synthetic")
        self.assertAlmostEqual(result["bias_reconstruction_minus_reference_km3_year"], 7.5)
        self.assertAlmostEqual(result["rmse_km3_year"], np.sqrt(85.5))
        self.assertAlmostEqual(result["reference_trend_slope"], 2.)
        self.assertAlmostEqual(result["reconstruction_trend_slope"], 3.)
        self.assertAlmostEqual(result["difference_trend_slope"], 1.)

    def test_missing_or_duplicate_prediction_rejected(self):
        obs = pd.Series([1., 2., 3.], index=[2011, 2012, 2013])
        for pred in [obs.drop(2012), pd.concat([obs, obs.iloc[:1]])]:
            with self.assertRaises(ValueError):
                paired_metrics(obs, pred, "invalid")

    def test_constant_series_correlation_undefined(self):
        obs = pd.Series([1., 1., 1.], index=[2011, 2012, 2013])
        self.assertTrue(np.isnan(paired_metrics(obs, obs, "constant")["pearson_r"]))

    def test_hac_matches_independent_library_for_contiguous_years(self):
        years = np.arange(2011, 2026)
        values = 200 + 2 * np.arange(15) + np.array([3, 5, -4, 8, 4, 1, -3, 7, 3, 9, -5, 8, 2, 4, -2])
        reference = sm.OLS(values, sm.add_constant(years - years.mean())).fit(
            cov_type="HAC", cov_kwds={"maxlags": 1, "use_correction": True}, use_t=True)
        result = slope_summary(years, values)
        self.assertAlmostEqual(result["slope"], reference.params[1])
        np.testing.assert_allclose([result["hac1_95_low"], result["hac1_95_high"]], reference.conf_int()[1])

    def test_hac_does_not_join_across_calendar_gaps(self):
        years = np.array([2011, 2013, 2015, 2017, 2019])
        values = np.array([200, 215, 205, 225, 210])
        # With no adjacent calendar years, HAC(1) reduces to HC1.
        reference = sm.OLS(values, sm.add_constant(years - years.mean())).fit(cov_type="HC1", use_t=True)
        result = slope_summary(years, values)
        np.testing.assert_allclose([result["hac1_95_low"], result["hac1_95_high"]], reference.conf_int()[1])


class ExternalRegisterIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, cls.audit = build()

    def test_headlines_reproduced(self):
        metric = self.tables["validation_metrics"].iloc[0]
        self.assertEqual(metric.n, 15)
        self.assertAlmostEqual(metric.bias_reconstruction_minus_reference_km3_year, -23.297191, places=5)
        self.assertAlmostEqual(metric.rmse_km3_year, 29.527944, places=5)
        self.assertAlmostEqual(metric.pearson_r, .827166, places=5)
        epoch = self.tables["epoch_comparison"].iloc[1]
        self.assertAlmostEqual(epoch.reference_change_km3_year, -35.948337, places=5)
        self.assertAlmostEqual(epoch.reconstruction_change_km3_year, -52.273252, places=5)

    def test_qualifications_not_discarded(self):
        pair = self.tables["annual_comparison"].loc[2011:2025]
        self.assertEqual(pair.is_direct_tailwater_value.sum(), 5)
        self.assertTrue(pair.loc[2025, "preliminary_edition_watermark"])
        self.assertTrue(pair.loc[2021, "source_conflict"])
        self.assertFalse(self.audit["calibration_refitted"])
        self.assertFalse(self.audit["main_budget_changed"])

    def test_overlap_uses_actual_calendar_month_lengths(self):
        # GRDC values are not redistributable, so only their presence is checked here.
        volume = self.tables["historical_overlap"].loc[2008:2010, "grdc_calendar_volume_km3_year"]
        self.assertEqual(list(volume.index), [2008, 2009, 2010])
        self.assertTrue((volume > 0).all())

    def test_scenario_change_is_only_the_selected_year(self):
        sensitivity = self.tables["source_choice_sensitivity"].set_index("comparison")
        pair = self.tables["annual_comparison"]
        shift = (215.83 - pair.loc[2021, "reference_km3_year"]) / 8
        actual = (sensitivity.loc["2021_operator", "reference_epoch_change_2018_2025"]
                  - sensitivity.loc["register_recipe", "reference_epoch_change_2018_2025"])
        self.assertAlmostEqual(actual, shift)
        self.assertEqual(sensitivity.reconstruction_epoch_change_2018_2025.nunique(), 1)


if __name__ == "__main__":
    unittest.main()

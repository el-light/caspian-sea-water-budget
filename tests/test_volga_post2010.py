import unittest

import numpy as np
import pandas as pd

from validate_volga_post2010 import annual_complete, match_years, metrics, check_frozen_inputs


class VolgaValidationTests(unittest.TestCase):
    def test_complete_years_and_partial_year(self):
        s = pd.Series(1., index=pd.date_range("2011-01-01", periods=15, freq="MS"))
        annual = annual_complete(s)
        self.assertEqual(annual.loc[2011, "reconstructed_km3_year"], 12.)
        self.assertTrue(np.isnan(annual.loc[2012, "reconstructed_km3_year"]))
        self.assertEqual(annual.loc[2012, "valid_months"], 3)

    def test_missing_month_is_not_zero_or_annualized(self):
        s = pd.Series(1., index=pd.date_range("2011-01-01", periods=12, freq="MS"))
        s.iloc[5] = np.nan
        self.assertTrue(np.isnan(annual_complete(s).iloc[0].reconstructed_km3_year))

    def test_duplicate_month_even_different_days_rejected(self):
        s = pd.Series([1., 2.], index=pd.to_datetime(["2011-01-01", "2011-01-31"]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            annual_complete(s)

    def test_no_training_year_leakage(self):
        obs = pd.DataFrame({"year": [2010], "observed_km3_year": [250.]})
        with self.assertRaisesRegex(ValueError, "strictly after"):
            match_years(obs, pd.DataFrame())

    def test_source_mixing_rejected(self):
        obs = pd.DataFrame({"year": [2011, 2012], "observed_km3_year": [250., 260.],
                            "source_id": ["gauge_a", "gauge_b"]})
        with self.assertRaisesRegex(ValueError, "pool"):
            match_years(obs, pd.DataFrame())

    def test_duplicate_observation_year_rejected(self):
        obs = pd.DataFrame({"year": [2011, 2011], "observed_km3_year": [250., 260.]})
        with self.assertRaisesRegex(ValueError, "unique"):
            match_years(obs, pd.DataFrame())

    def test_incomplete_matching_year_rejected(self):
        s = pd.Series(1., index=pd.date_range("2011-01-01", periods=11, freq="MS"))
        obs = pd.DataFrame({"year": [2011], "observed_km3_year": [250.]})
        with self.assertRaisesRegex(ValueError, "twelve"):
            match_years(obs, annual_complete(s))

    def test_matching_by_year_not_input_order(self):
        s = pd.Series(1., index=pd.date_range("2011-01-01", periods=24, freq="MS"))
        s.loc["2012"] = 2.
        obs = pd.DataFrame({"year": [2012, 2011], "observed_km3_year": [24., 12.]})
        pair = match_years(obs, annual_complete(s))
        self.assertEqual(pair.year.tolist(), [2011, 2012])
        self.assertTrue((pair.error_reconstructed_minus_observed_km3_year == 0).all())

    def test_known_bias_rmse_and_paired_trend(self):
        x = np.arange(2011, 2021)
        obs = 250 + 2 * (x - 2011)
        rec = obs + 5 + 3 * (x - 2011)
        result = metrics(pd.DataFrame({"year": x, "observed_km3_year": obs,
                                       "reconstructed_km3_year": rec}))
        self.assertAlmostEqual(result["bias_rec_minus_obs_km3_year"], 18.5)
        self.assertAlmostEqual(result["rmse_km3_year"], np.sqrt(np.mean((rec-obs)**2)))
        self.assertAlmostEqual(result["observed_trend_slope"], 2.)
        self.assertAlmostEqual(result["reconstructed_trend_slope"], 5.)
        self.assertAlmostEqual(result["difference_trend_slope"], 3.)

    def test_real_calendar_gaps_used_for_trend(self):
        x = np.array([2011, 2013, 2018, 2020])
        result = metrics(pd.DataFrame({"year": x, "observed_km3_year": 2*x,
                                       "reconstructed_km3_year": 3*x}))
        self.assertAlmostEqual(result["difference_trend_slope"], 1.)
        self.assertTrue(np.isnan(result["difference_trend_ci95_low_hac1"]))

    def test_perfect_predictions(self):
        x = np.arange(2011, 2021)
        y = np.array([210, 250, 265, 220, 195, 270, 280, 250, 225, 290.])
        result = metrics(pd.DataFrame({"year": x, "observed_km3_year": y,
                                       "reconstructed_km3_year": y}))
        self.assertEqual(result["rmse_km3_year"], 0.)
        self.assertEqual(result["bias_rec_minus_obs_km3_year"], 0.)
        self.assertAlmostEqual(result["pearson_r"], 1.)
        self.assertEqual(result["difference_trend_slope"], 0.)

    def test_constant_series_has_undefined_correlation(self):
        result = metrics(pd.DataFrame({"year": np.arange(2011, 2015),
                                       "observed_km3_year": [250.]*4,
                                       "reconstructed_km3_year": [260.]*4}))
        self.assertTrue(np.isnan(result["pearson_r"]))

    def test_negative_and_infinite_volumes_rejected(self):
        for bad in [-1., np.inf]:
            with self.assertRaises(ValueError):
                annual_complete(pd.Series([bad], index=pd.to_datetime(["2011-01-01"])))

    def test_frozen_project_inputs(self):
        self.assertEqual(check_frozen_inputs()["calibration_months"], 372)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import pandas as pd

from experiment_volga_alternatives import (
    ROOT, OBS, RAW, ORIGINAL, METHODS, Fitted, annual_sum, budget_sensitivity,
    check_frozen, complete_mean, epoch_contrasts, evaluate_window, fit_method,
    linear_fit, paired_metrics, predict_annual, select_development,
)


class AlternativeMethodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.monthly = pd.read_csv(ROOT / "output/caspian_master_monthly_dataset.csv",
                                  parse_dates=["date"]).set_index("date")

    def test_frozen_inputs_and_manuscripts(self):
        self.assertGreaterEqual(len(check_frozen()), 10)

    def test_complete_years_only(self):
        s = pd.Series(1., index=pd.date_range("2000-01-01", periods=15, freq="MS"))
        a = annual_sum(s)
        self.assertEqual(a.loc[2000], 12.)
        self.assertTrue(np.isnan(a.loc[2001]))

    def test_missing_month_not_zero(self):
        s = pd.Series(1., index=pd.date_range("2000-01-01", periods=12, freq="MS"))
        s.iloc[2] = np.nan
        self.assertTrue(np.isnan(annual_sum(s).iloc[0]))

    def test_duplicate_calendar_month_rejected(self):
        s = pd.Series([1., 2.], index=pd.to_datetime(["2000-01-01", "2000-01-31"]))
        with self.assertRaises(ValueError):
            annual_sum(s)

    def test_unsorted_months_rejected(self):
        s = pd.Series([1., 2.], index=pd.to_datetime(["2000-02-01", "2000-01-01"]))
        with self.assertRaises(ValueError):
            annual_sum(s)

    def test_negative_storage_allowed_but_negative_discharge_rejected(self):
        s = pd.Series(-1., index=pd.date_range("2000-01-01", periods=12, freq="MS"))
        self.assertEqual(annual_sum(s, False).iloc[0], -12.)
        with self.assertRaises(ValueError):
            annual_sum(s)

    def test_infinite_values_rejected(self):
        s = pd.Series([np.inf], index=pd.to_datetime(["2000-01-01"]))
        with self.assertRaises(ValueError):
            annual_sum(s)

    def test_linear_fit_matches_independent_lstsq(self):
        x = np.array([2., 4., 8., 10., 15.])
        y = np.array([5., 5., 9., 12., 16.])
        slope, intercept = linear_fit(x, y)
        other = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
        np.testing.assert_allclose([intercept, slope], other, atol=1e-12)

    def test_constant_predictor_rejected(self):
        with self.assertRaises(ValueError):
            linear_fit(np.ones(10), np.arange(10))

    def test_original_prediction_reproduced_from_training_only(self):
        model = fit_method(self.monthly, "monthly_ols", 2010)
        self.assertEqual(model.n_months, 372)
        self.assertEqual(len(model.train_years), 31)
        self.assertNotIn(1991, model.train_years)
        pred = predict_annual(model, self.monthly).prediction_km3_year
        np.testing.assert_allclose(pred, annual_sum(self.monthly[ORIGINAL]), atol=1e-5, rtol=0, equal_nan=True)

    def test_annual_fit_independent_polyfit(self):
        model = fit_method(self.monthly, "annual_ols", 2010)
        a = self.monthly[[OBS, RAW]].groupby(self.monthly.index.year).sum(min_count=12).loc[:2010].dropna()
        beta, intercept = np.polyfit(a[RAW], a[OBS], 1)
        np.testing.assert_allclose([model.slope, model.intercept], [beta, intercept], atol=1e-10)

    def test_month_fixed_effects_independent_dummy_regression(self):
        model = fit_method(self.monthly, "monthly_anomaly", 2010)
        p = self.monthly.loc[self.monthly.index.year.isin(model.train_years), [OBS, RAW]].dropna()
        dummies = np.eye(12)[p.index.month - 1]
        coef = np.linalg.lstsq(np.column_stack([dummies, p[RAW].to_numpy()]), p[OBS], rcond=None)[0]
        np.testing.assert_allclose([model.month_intercepts[m] for m in range(1, 13)], coef[:12], atol=1e-10)
        self.assertAlmostEqual(model.slope, coef[-1], places=11)

    def test_recent_window_uses_calendar_years_not_row_count(self):
        model = fit_method(self.monthly, "annual_recent15", 2004)
        self.assertEqual(model.first_year, 1990)
        self.assertEqual(model.last_year, 2004)
        self.assertEqual(len(model.train_years), 14)  # Missing 1991 remains missing.
        final = fit_method(self.monthly, "annual_recent15", 2010)
        self.assertEqual(final.train_years, list(range(1996, 2011)))

    def test_no_future_data_in_any_coefficients(self):
        mutated = self.monthly.copy()
        mutated.loc[mutated.index.year > 2004, [OBS, RAW]] = [10000., 90000.]
        for method in METHODS:
            self.assertEqual(fit_method(self.monthly, method, 2004), fit_method(mutated, method, 2004))

    def test_selection_does_not_use_terminal_or_post2010_data(self):
        mutated = self.monthly.copy()
        mutated.loc[mutated.index.year > 2004, [OBS, RAW]] = [10000., 90000.]
        original = select_development(self.monthly)
        altered = select_development(mutated)
        self.assertEqual(original[0], altered[0])
        pd.testing.assert_frame_equal(original[1], altered[1])
        pd.testing.assert_frame_equal(original[3], altered[3])
        self.assertEqual(set(original[3].year), set(range(1990, 2005)) - {1991})

    def test_overlapping_train_test_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_window(self.monthly, 2004, 2004, 2010)
        with self.assertRaises(ValueError):
            fit_method(self.monthly, "annual_ols", 2011)

    def test_climatology_is_nonzero_training_mean(self):
        model = fit_method(self.monthly, "annual_climatology", 2004)
        pred = predict_annual(model, self.monthly).prediction_km3_year.dropna()
        expected = annual_sum(self.monthly[OBS]).loc[:2004].mean()
        np.testing.assert_allclose(pred, expected, atol=1e-10)
        self.assertGreater(expected, 0)

    def test_clipping_and_extrapolation_flags(self):
        idx = pd.date_range("2000-01-01", periods=15, freq="MS")
        month = pd.DataFrame({RAW: 1.}, index=idx)
        fit = Fitted("annual_ols", 1999, 1990, 1999, list(range(1990, 2000)), 120,
                     1., -20., {}, 20., 50.)
        pred = predict_annual(fit, month)
        self.assertEqual(pred.loc[2000, "prediction_km3_year"], 0.)
        self.assertEqual(pred.loc[2000, "n_clipped_values"], 1)
        self.assertTrue(pred.loc[2000, "outside_training_annual_runoff_range"])
        self.assertTrue(np.isnan(pred.loc[2001, "prediction_km3_year"]))

    def test_all_prediction_diagnostics_keep_year_key_and_flag_2023(self):
        records = []
        for method in METHODS:
            pred = predict_annual(fit_method(self.monthly, method, 2010), self.monthly)
            self.assertEqual(pred.index.name, "year")
            self.assertTrue(pred.loc[2023, "outside_training_annual_runoff_range"])
            self.assertFalse(pred.loc[2026, "complete_year"])
            self.assertTrue(np.isnan(pred.loc[2026, "prediction_km3_year"]))
            records.append(pred.reset_index().assign(method=method))
        all_records = pd.concat(records)
        self.assertFalse(all_records.year.isna().any())
        self.assertFalse(all_records.duplicated(["method", "year"]).any())

    def test_centered_rmse_decomposition(self):
        m = paired_metrics([2000, 2001, 2002], [100, 200, 250], [130, 190, 230])
        self.assertAlmostEqual(m["rmse_km3_year"] ** 2,
                               m["centered_rmse_km3_year"] ** 2 + m["bias_km3_year"] ** 2)

    def test_actual_year_trends_and_bias_sign(self):
        years = np.array([1990, 1992, 2000, 2005])
        obs = 100. + 2 * (years - 1990)
        pred = obs + 5. + 3 * (years - 1990)
        met = paired_metrics(years, obs, pred)
        self.assertAlmostEqual(met["trend_difference_km3_year_per_year"], 3.)
        self.assertAlmostEqual(met["bias_km3_year"], np.mean(pred - obs))
        self.assertAlmostEqual(met["rmse_km3_year"], np.sqrt(np.mean((pred - obs) ** 2)))

    def test_metrics_reject_unmatched_and_duplicate_years(self):
        with self.assertRaises(ValueError):
            paired_metrics([2000, 2000, 2001], [1, 2, 3], [1, 2, 3])
        with self.assertRaises(ValueError):
            paired_metrics([2000, 2001, 2002], [1, 2, 3], [1, 2, np.nan])

    def test_perfect_predictions_and_constant_correlation(self):
        m = paired_metrics([2000, 2001, 2002], [2, 3, 4], [2, 3, 4])
        self.assertEqual(m["rmse_km3_year"], 0.)
        self.assertEqual(m["nse"], 1.)
        m = paired_metrics([2000, 2001, 2002], [2, 3, 4], [3, 3, 3])
        self.assertTrue(np.isnan(m["pearson_r"]))

    def test_incomplete_epoch_rejected(self):
        with self.assertRaises(ValueError):
            complete_mean(pd.Series([1., 2.], index=[2000, 2002]), 2000, 2002)

    def test_epoch_comparison_and_budget_algebra(self):
        a = pd.DataFrame({m: annual_sum(self.monthly[ORIGINAL]) for m in METHODS})
        a["annual_ols"] += 10.
        epochs = epoch_contrasts(a).set_index("method")
        # A constant offset must cancel in a homogeneous epoch difference.
        self.assertAlmostEqual(epochs.loc["monthly_ols", "delta_recent_minus_baseline_km3_year"],
                               epochs.loc["annual_ols", "delta_recent_minus_baseline_km3_year"])
        self.assertAlmostEqual(epochs.loc["monthly_ols", "delta_recent_minus_baseline_km3_year"], -52.3, delta=.1)
        budget = budget_sensitivity(self.monthly, a)
        original = budget.loc[budget.method == "monthly_ols"].set_index("period")
        alternative = budget.loc[budget.method == "annual_ols"].set_index("period")
        np.testing.assert_allclose(alternative.residual_km3_year - original.residual_km3_year, -10., atol=1e-10)
        for col in ["storage_change_km3_year", "sea_pe_km3_year", "nonvolga_km3_year"]:
            np.testing.assert_allclose(original[col], alternative[col])


if __name__ == "__main__":
    unittest.main()

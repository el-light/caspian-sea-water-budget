import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from build_caspian_optimized_pipeline import compose_grdc_calibration_targets, add_inflow_calibrations_and_balance
from caspian_review_checks import (
    calendar_block_starts, calendar_lag, complete_annual, epoch_mean,
    ncep_flux_cm_month, pe_comparison,
)


class TargetSupportTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"grdc_ural_kushum_km3_month": [10., np.nan, 0.],
                             "grdc_ural_orenburg_km3_month": [3., 4., 2.],
                             "grdc_sefirdrud_shahrud_looshan_km3_month": [1., np.nan, 0.],
                             "grdc_sefirdrud_qezel_owzan_gilvan_km3_month": [2., 5., 0.]},
                            index=pd.date_range("2000-01-01", periods=3, freq="MS"))

    def test_missing_tributary_is_not_zero(self):
        got = compose_grdc_calibration_targets(self.frame())
        self.assertEqual(got.grdc_sefirdrud_component_sum_km3_month.iloc[0], 3.)
        self.assertTrue(np.isnan(got.grdc_sefirdrud_component_sum_km3_month.iloc[1]))
        self.assertEqual(got.grdc_sefirdrud_component_sum_km3_month.iloc[2], 0.)

    def test_absent_tributary_column_is_not_zero(self):
        got = compose_grdc_calibration_targets(self.frame().drop(columns="grdc_sefirdrud_qezel_owzan_gilvan_km3_month"))
        self.assertTrue(got.grdc_sefirdrud_component_sum_km3_month.isna().all())

    def test_upstream_station_does_not_fill_downstream(self):
        got = compose_grdc_calibration_targets(self.frame())
        np.testing.assert_allclose(got.grdc_ural_best_km3_month, [10., np.nan, 0.], equal_nan=True)

    def test_absent_kushum_is_unavailable(self):
        got = compose_grdc_calibration_targets(self.frame().drop(columns="grdc_ural_kushum_km3_month"))
        self.assertTrue(got.grdc_ural_best_km3_month.isna().all())

    def test_primitive_fields_unchanged(self):
        original = self.frame()
        got = compose_grdc_calibration_targets(original)
        pd.testing.assert_frame_equal(original, got[original.columns])

    def test_same_rules_apply_to_m3s(self):
        original = self.frame()
        original.columns = original.columns.str.replace("km3_month", "m3s")
        got = compose_grdc_calibration_targets(original)
        np.testing.assert_allclose(got.grdc_sefirdrud_component_sum_m3s, [3., np.nan, 0.], equal_nan=True)
        self.assertTrue(np.isnan(got.grdc_ural_best_m3s.iloc[1]))

    def test_failed_fit_has_no_raw_runoff_fallback(self):
        f = self.frame().assign(runoff_sefirdroor_km3_proxy=[10., 11., 12.])
        f = compose_grdc_calibration_targets(f)
        got, fits = add_inflow_calibrations_and_balance(f)
        self.assertTrue(got.inflow_sefirdroor_km3_best.isna().all())
        self.assertEqual(fits.set_index("basin").loc["sefirdroor", "status"], "insufficient_overlap")

    def test_stale_predictions_cannot_survive_failed_fit(self):
        f = self.frame().assign(inflow_sefirdroor_km3_calibrated_proxy=999.,
                                inflow_sefirdroor_km3_best=999., runoff_sefirdroor_km3_proxy=100.)
        got, _ = add_inflow_calibrations_and_balance(f)
        self.assertTrue(got.inflow_sefirdroor_km3_best.isna().all())

    def test_old_derived_targets_cannot_bypass_primitive_checks(self):
        f = self.frame().assign(grdc_sefirdrud_component_sum_km3_month=999.,
                                grdc_ural_best_km3_month=999.)
        got, _ = add_inflow_calibrations_and_balance(f)
        self.assertEqual(got.grdc_ural_best_km3_month.iloc[0], 10.)
        self.assertTrue(np.isnan(got.grdc_ural_best_km3_month.iloc[1]))
        self.assertEqual(got.grdc_sefirdrud_component_sum_km3_month.iloc[0], 3.)
        self.assertTrue(np.isnan(got.grdc_sefirdrud_component_sum_km3_month.iloc[1]))

    def test_explicit_raw_basins_still_available(self):
        got, _ = add_inflow_calibrations_and_balance(self.frame().assign(runoff_atrek_km3_proxy=1., runoff_emba_km3_proxy=2.))
        self.assertTrue(got.inflow_atrek_km3_best.eq(1.).all())
        self.assertTrue(got.inflow_emba_km3_best.eq(2.).all())
        self.assertTrue(got.inflow_atrek_source.eq("raw_proxy").all())
        self.assertTrue(got.estimated_river_inflow_km3.isna().all())

    def test_missing_required_component_propagates_to_residual(self):
        f = self.frame().assign(pe_sea_km3=-10., caspian_storage_change_km3=-5.,
                                estimated_river_inflow_km3=100., estimated_balance_km3=90.,
                                water_balance_residual_km3=-95.)
        got, _ = add_inflow_calibrations_and_balance(f)
        self.assertTrue(got.estimated_river_inflow_km3.isna().all())
        self.assertTrue(got.estimated_balance_km3.isna().all())
        self.assertTrue(got.water_balance_residual_km3.isna().all())


class CalendarTests(unittest.TestCase):
    def test_contiguous_series_all_valid(self):
        idx = pd.date_range("2000-01-01", periods=36, freq="MS")
        np.testing.assert_array_equal(calendar_block_starts(idx, 24), np.arange(13))

    def test_blocks_never_cross_gap(self):
        idx = pd.date_range("1979-01-01", "2010-12-01", freq="MS")
        idx = idx[idx.year != 1991]
        starts = calendar_block_starts(idx, 24)
        self.assertEqual(len(idx)-24+1-len(starts), 23)
        for start in starts:
            self.assertTrue(np.all(np.diff(idx[start:start+24].to_period("M").asi8) == 1))

    def test_invalid_block_rejected(self):
        idx = pd.date_range("2000-01-01", periods=12, freq="MS")
        for block in (0, -1, 13, 1.5):
            with self.assertRaises(ValueError):
                calendar_block_starts(idx, block)

    def test_no_consecutive_block_rejected(self):
        with self.assertRaises(ValueError):
            calendar_block_starts(pd.to_datetime(["2000-01-01", "2000-03-01"]), 2)

    def test_duplicates_and_unsorted_rejected(self):
        idx = pd.to_datetime(["2000-01-01", "2000-02-01"])
        for bad in (idx[::-1], idx.append(idx[:1])):
            with self.assertRaises(ValueError):
                calendar_block_starts(bad, 1)

    def test_lag_does_not_jump_year_gap(self):
        s = pd.Series([10., 20.], index=pd.to_datetime(["1990-12-01", "1992-01-01"]))
        got = calendar_lag(s, 1)
        self.assertEqual(list(got.index), list(pd.to_datetime(["1991-01-01", "1992-02-01"])))
        self.assertTrue(got.reindex(s.index).isna().all())

    def test_complete_annual_keeps_true_zero(self):
        s = pd.Series(0., index=pd.date_range("2000-01-01", periods=24, freq="MS"))
        s.iloc[0] = np.nan
        got = complete_annual(s)
        self.assertTrue(np.isnan(got.loc[2000]))
        self.assertEqual(got.loc[2001], 0.)

    def test_duplicate_cannot_masquerade_as_complete_year(self):
        s = pd.Series(1., index=pd.date_range("2000-01-01", periods=11, freq="MS"))
        with self.assertRaises(ValueError):
            complete_annual(pd.concat([s, s.iloc[-1:]]))

    def test_missing_whole_year_cannot_shorten_epoch(self):
        s = pd.Series(1., index=pd.date_range("2000-01-01", periods=12, freq="MS"))
        with self.assertRaises(ValueError):
            epoch_mean(s, 2000, 2001)


class AtmosphericTests(unittest.TestCase):
    def test_flux_units_and_month_lengths(self):
        idx = pd.to_datetime(["2000-02-01", "2001-02-01", "2001-04-01"])
        p = pd.Series(1/86400, index=idx)  # 1 mm per day
        e = pd.Series(2*2.5e6/86400, index=idx)  # 2 mm per day
        got = ncep_flux_cm_month(p, e)
        np.testing.assert_allclose(got.p_cm, [2.9, 2.8, 3.])
        np.testing.assert_allclose(got.e_loss_cm, [5.8, 5.6, 6.])

    def test_flux_month_mismatch_rejected(self):
        p = pd.Series([1.], index=pd.to_datetime(["2000-01-01"]))
        e = pd.Series([1.], index=pd.to_datetime(["2000-02-01"]))
        with self.assertRaises(ValueError):
            ncep_flux_cm_month(p, e)

    def frames(self):
        idx = pd.date_range("1993-01-01", "2025-12-01", freq="MS")
        master = pd.DataFrame({"pe_sea_cm": -2., "caspian_area_km2": np.where(idx.year < 2018, 400000., 300000.)}, index=idx)
        ncep = pd.DataFrame({"polygon_pe_cm": -2., "native_water_pe_cm": -2.}, index=idx)
        return master, ncep

    def test_identical_products_identical_results_on_each_basis(self):
        m, n = self.frames()
        monthly, out = pe_comparison(m, n)
        for basis, expected in (("dynamic_area", 24.), ("fixed_area", 0.)):
            np.testing.assert_allclose(out.loc[out.area_basis == basis, "change_km3_year"], expected)

    def test_missing_month_cannot_be_silently_dropped(self):
        m, n = self.frames()
        for bad_m, bad_n in ((m.iloc[1:], n), (m, n.iloc[1:])):
            with self.assertRaises(ValueError):
                pe_comparison(bad_m, bad_n)

    def test_missing_value_rejected(self):
        m, n = self.frames()
        n.iloc[3, 0] = np.nan
        with self.assertRaises(ValueError):
            pe_comparison(m, n)

    def test_missing_area_rejected(self):
        m, n = self.frames()
        m.iloc[0, 1] = np.nan
        with self.assertRaises(ValueError):
            pe_comparison(m, n)

    def test_invalid_latent_heat_rejected(self):
        p = pd.Series([1.], index=pd.to_datetime(["2000-01-01"]))
        for value in (0, -1, np.inf):
            with self.assertRaises(ValueError):
                ncep_flux_cm_month(p, p, value)


if __name__ == "__main__":
    unittest.main()

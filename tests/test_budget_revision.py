"""Revision-specific controls; no mutation of project data or earlier outputs."""
import unittest

import numpy as np
import pandas as pd

from docs.budget_revision import rebuild as r


class BudgetRevisionUnitTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2000-01-01", "2001-12-01", freq="MS")
        self.shape = pd.Series(np.arange(1, 25, dtype=float), index=self.index)

    def test_annual_allocation_conservation(self):
        total = pd.Series({2000: 123.456789, 2001: 200.})
        out = r.allocate_annual(total, self.shape)
        np.testing.assert_allclose(r.annual(out), total, atol=1e-12)
        np.testing.assert_allclose(out.loc["2000"]/out.loc["2000"].sum(), self.shape.loc["2000"]/self.shape.loc["2000"].sum())

    def test_allocation_missing_month_is_error(self):
        with self.assertRaises(ValueError):
            r.allocate_annual(pd.Series({2000: 100.}), self.shape.drop(self.index[2]))

    def test_allocation_negative_weight_is_error(self):
        self.shape.iloc[0] = -1
        with self.assertRaises(ValueError): r.allocate_annual(pd.Series({2000: 100.}), self.shape)

    def test_allocation_zero_year_is_error(self):
        self.shape.loc["2000"] = 0
        with self.assertRaises(ValueError): r.allocate_annual(pd.Series({2000: 100.}), self.shape)

    def test_missing_month_is_not_zero_annual(self):
        self.shape.iloc[4] = np.nan
        self.assertTrue(np.isnan(r.annual(self.shape).loc[2000]))

    def test_annual_duplicates_rejected(self):
        with self.assertRaises(ValueError): r.annual(pd.concat([self.shape, self.shape.iloc[:1]]))

    def test_period_incomplete_rejected(self):
        with self.assertRaises(ValueError): r.period_values(self.shape)

    def test_tributary_completion_not_partial_sum(self):
        a = pd.Series([1., 2., np.nan, np.nan, 0.])
        b = pd.Series([4., np.nan, 6., np.nan, 0.])
        actual = r.complete_tributaries(a, b, 3.)
        np.testing.assert_allclose(actual, [5., 8., 8., np.nan, 0.], equal_nan=True)

    def test_ratio_must_be_positive(self):
        with self.assertRaises(ValueError): r.complete_tributaries(self.shape, self.shape, 0.)

    def test_fit_minimum_is_enforced(self):
        with self.assertRaises(ValueError): r.fit(self.shape.iloc[:11], self.shape.iloc[:11])

    def test_sefidrud_extension_retains_target_and_adjusts_only_missing(self):
        ix = pd.date_range('2011-01-01', '2020-12-01', freq='MS')
        model = pd.Series(3., index=ix)
        target = pd.Series(2., index=ix)
        target.loc['2016-10':] = np.nan
        result, info = r.sefidrud_extension(target, model)
        np.testing.assert_allclose(result, 2.)
        self.assertEqual(info['adjustment_months'], 60)
        self.assertAlmostEqual(info['adjustment_factor'], 2/3)
        model.loc['2017':] = 99.
        _, changed = r.sefidrud_extension(target, model)
        self.assertEqual(changed['adjustment_factor'], info['adjustment_factor'])

    def test_sefidrud_partial_year_adjustment_uses_exact_months(self):
        ix = pd.date_range('2011-01-01', '2017-12-01', freq='MS')
        pred = pd.Series(2., index=ix)
        target = pred.copy()
        target.loc['2016-10':] = np.nan
        _, meta = r.sefidrud_extension(target, pred, '2016-09-01')
        self.assertEqual(meta['adjustment_months'], 69)
        with self.assertRaises(ValueError):
            r.sefidrud_extension(target, pred, '2016-12-01')

    def test_sefidrud_unadjusted_extension_is_still_target_first(self):
        pred = self.shape.copy()
        target = self.shape * 2
        target.iloc[-3:] = np.nan
        result, _ = r.sefidrud_extension(target, pred, None)
        np.testing.assert_allclose(result.iloc[:-3], target.iloc[:-3])
        np.testing.assert_allclose(result.iloc[-3:], pred.iloc[-3:])

    def test_sefidrud_negative_target_is_rejected(self):
        target = self.shape.copy()
        target.iloc[0] = -1
        with self.assertRaises(ValueError):
            r.sefidrud_extension(target, self.shape, None)

    def test_regression_clips_not_silently_falls_back(self):
        x = pd.Series(np.arange(24.), index=self.index)
        pred,meta,_=r.fit(x,2*x-3)
        self.assertAlmostEqual(meta["slope"],2.)
        self.assertEqual(pred.iloc[0],0.)


class BudgetRevisionSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.master=r.read_monthly(r.MASTER)
        cls.annual_sources,cls.vm,_=r.references(cls.master)

    def test_required_preview(self):
        before,controls=r.controls(self.master,self.vm)
        self.assertAlmostEqual(controls["volga_change_km3_year"],-37.1985714285714,8)
        self.assertAlmostEqual(controls["residual_change_km3_year"],27.487777288604462,5)
        np.testing.assert_allclose(before.residual,before.storage-before.sea_pe-before.river)

    def test_no_2025_in_main_comparison(self):
        self.assertEqual(self.vm["composite"].index[-1],pd.Timestamp("2024-12-01"))
        self.assertEqual(len(self.vm["composite"]),384)
        self.assertEqual(self.master.caspian_level_cm.last_valid_index(),pd.Timestamp("2026-02-01"))

    def test_composite_all_years_not_grdc_splice(self):
        np.testing.assert_allclose(r.annual(self.vm["composite"]),self.annual_sources["composite"],rtol=0,atol=1e-10)
        self.assertAlmostEqual(self.annual_sources["composite"].loc[2024],210.5)
        self.assertAlmostEqual(self.annual_sources["composite_2024_dam"].loc[2024],232.1)

    def test_sefidrud_full_overlap_is_distinct_from_model_overlap(self):
        columns=["grdc_sefirdrud_shahrud_looshan_km3_month","grdc_sefirdrud_qezel_owzan_gilvan_km3_month"]
        self.assertEqual(len(r.read_monthly(r.GAUGES)[columns].dropna()),47)
        self.assertEqual(len(self.master[columns].dropna()),11)

    def test_storage_december_endpoint_identity(self):
        for _,(a,b) in r.PERIODS.items():
            actual=self.master.caspian_storage_change_km3.loc[str(a):str(b)].sum()/(b-a+1)
            expected=(self.master.caspian_volume_km3.loc[f"{b}-12-01"]-self.master.caspian_volume_km3.loc[f"{a-1}-12-01"])/(b-a+1)
            self.assertAlmostEqual(actual,expected,5)


if __name__=="__main__": unittest.main()

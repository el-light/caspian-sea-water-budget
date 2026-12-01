"""Independent arithmetic, source admission and invariants for F4/F5."""
import json
import os
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from docs.budget_revision import rebuild as b
from docs.budget_revision import kura_revision as k
from docs.budget_revision import sampling_uncertainty as s
from docs.budget_revision import rebuild_v6 as v

OUT = Path(os.environ.get("CASPIAN_V6_TEST_OUTPUT", str(b.ROOT / "output/budget_revision_20261105_v6")))


class KuraExtensionTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("1993-01-01", "2024-12-01", freq="MS")
        self.proxy = pd.Series(2., index=self.dates)
        self.observed = pd.Series(1., index=self.dates)
        self.observed.loc["2018":] = np.nan

    def test_ratio_of_volumes_and_observed_preservation(self):
        result, info = k.extend(self.observed, self.proxy, dates=self.dates)
        np.testing.assert_array_equal(result, np.ones(len(result)))
        self.assertEqual(info["factor"], .5)
        self.assertEqual(info["support_years"], "2013,2014,2015,2016,2017")
        self.assertEqual(info["extension_months"], 84)

    def test_unadjusted_preserves_observed_prefix(self):
        result, info = k.extend(self.observed, self.proxy, None, self.dates)
        np.testing.assert_array_equal(result.loc[:"2017"], self.observed.loc[:"2017"])
        self.assertTrue(result.loc["2018":].eq(2).all())
        self.assertEqual(info["support_year_count"], 0)

    def test_uses_ratio_of_totals_not_mean_of_ratios(self):
        self.proxy.loc["2017"] = 10.
        result, info = k.extend(self.observed, self.proxy, dates=self.dates)
        self.assertAlmostEqual(info["factor"], 5 / 18)

    def test_no_future_proxy_enters_adjustment(self):
        _, before = k.extend(self.observed, self.proxy, dates=self.dates)
        self.proxy.loc["2018":] *= 100
        _, after = k.extend(self.observed, self.proxy, dates=self.dates)
        self.assertEqual(before["factor"], after["factor"])

    def test_earlier_observations_do_not_enter_five_year_window(self):
        self.observed.loc[:"2012"] = 100
        _, info = k.extend(self.observed, self.proxy, dates=self.dates)
        self.assertEqual(info["factor"], .5)

    def test_seven_and_ten_year_support(self):
        for count, first in ((7, "2011"), (10, "2008")):
            _, info = k.extend(self.observed, self.proxy, count, self.dates)
            self.assertEqual(info["support_year_count"], count)
            self.assertTrue(info["support_years"].startswith(first))

    def test_internal_gap_raises(self):
        self.observed.loc["2001-03"] = np.nan
        with self.assertRaises(ValueError):
            k.extend(self.observed, self.proxy, dates=self.dates)

    def test_incomplete_last_year_raises(self):
        self.observed.loc["2017-12"] = np.nan
        with self.assertRaises(ValueError):
            k.extend(self.observed, self.proxy, dates=self.dates)

    def test_missing_prediction_not_zero(self):
        self.proxy.loc["2020-02"] = np.nan
        with self.assertRaises(ValueError):
            k.extend(self.observed, self.proxy, dates=self.dates)

    def test_zero_denominator_raises(self):
        self.proxy.loc["2013":"2017"] = 0.
        with self.assertRaises(ValueError):
            k.extend(self.observed, self.proxy, dates=self.dates)

    def test_negative_duplicate_and_infinite_rejected(self):
        negative = self.proxy.copy()
        negative.iloc[0] = -1
        for bad in (pd.concat([self.proxy, self.proxy.iloc[-1:]]), negative):
            with self.assertRaises(ValueError):
                k.extend(self.observed, bad, dates=self.dates)
        self.proxy.iloc[0] = np.inf
        with self.assertRaises(ValueError):
            k.extend(self.observed, self.proxy, dates=self.dates)


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"a": np.arange(32.) + np.sin(np.arange(32.)),
                                   "b": np.cos(np.arange(32.))}, index=range(1993, 2025))

    def test_welch_matches_closed_formula_and_scipy(self):
        rows, _ = s.summarize(self.frame)
        x, y = self.frame.a.loc[1993:2002], self.frame.a.loc[2018:2024]
        row = rows.iloc[0]
        expected = np.sqrt(np.var(x, ddof=1)/10 + np.var(y, ddof=1)/7)
        self.assertAlmostEqual(row.welch_se_km3_year, expected, 12)
        ref = ttest_ind(y, x, equal_var=False)
        self.assertAlmostEqual(row.change_km3_year / row.welch_se_km3_year, ref.statistic, 12)
        self.assertAlmostEqual(row.welch_df, ref.df, 12)
        self.assertAlmostEqual(row.iid_welch_95_low_km3_year, ref.confidence_interval().low, 12)

    def test_hac_zero_equals_sample_covariance_over_n(self):
        values = self.frame.iloc[:10]
        np.testing.assert_allclose(s.mean_covariance(values, 0), values.cov().to_numpy()/10, atol=1e-12)

    def test_hac_matches_statsmodels_with_correction(self):
        from statsmodels.regression.linear_model import OLS
        from statsmodels.stats.sandwich_covariance import cov_hac
        for values in (self.frame.iloc[:10].a.to_numpy(), self.frame.iloc[-7:].a.to_numpy()):
            model = OLS(values, np.ones((len(values), 1))).fit()
            for lag in (0, 1, 2):
                np.testing.assert_allclose(s.mean_covariance(values, lag), cov_hac(model, nlags=lag, use_correction=True), atol=1e-12)

    def test_paired_covariance_not_root_sum_of_squares(self):
        self.frame["b"] = 2 * self.frame.a
        self.frame["difference"] = self.frame.a - self.frame.b
        rows, covariance = s.summarize(self.frame)
        rows = rows.set_index("component")
        self.assertAlmostEqual(rows.loc["difference", "welch_se_km3_year"], rows.loc["a", "welch_se_km3_year"], 12)
        for lag in (0, 1, 2):
            mat = covariance.loc[covariance.lag.eq(lag)].pivot(index="component_a", columns="component_b", values="covariance_of_change_km6_year2")
            self.assertAlmostEqual(mat.loc["difference", "difference"], mat.loc["a", "a"] + mat.loc["b", "b"] - 2 * mat.loc["a", "b"], 10)

    def test_hac_is_within_epochs_not_joined_across_gap(self):
        rows, _ = s.summarize(self.frame)
        expected = s.mean_covariance(self.frame.a.loc[1993:2002], 1)[0, 0] + s.mean_covariance(self.frame.a.loc[2018:2024], 1)[0, 0]
        self.assertAlmostEqual(rows.iloc[0].hac1_se_km3_year**2, expected, 12)
        self.frame.loc[2003:2017] = 1e9
        changed, _ = s.summarize(self.frame)
        pd.testing.assert_frame_equal(rows, changed)

    def test_missing_or_duplicate_year_rejected(self):
        for frame in (self.frame.drop(index=1999), pd.concat([self.frame, self.frame.iloc[-1:]])):
            with self.assertRaises(ValueError):
                s.summarize(frame)

    def test_hac_invalid_input_rejected(self):
        for values, lag in (([1, 2], 0), ([1, 2, np.nan], 1), ([1, 2, 3], 3)):
            with self.assertRaises(ValueError):
                s.mean_covariance(values, lag)

    def test_constant_series_zero_se(self):
        frame = self.frame * 0 + 3
        rows, _ = s.summarize(frame)
        self.assertTrue(rows.welch_se_km3_year.eq(0).all())
        self.assertTrue(rows.hac1_se_km3_year.eq(0).all())


class V6OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.master = b.read_monthly(b.MASTER)
        cls.variants, cls.params, _, _, _ = k.build(cls.master)
        cls.monthly = pd.read_csv(OUT / "budget_monthly.csv", index_col=0, parse_dates=True)
        cls.annual = pd.read_csv(OUT / "budget_annual.csv", index_col=0)
        cls.old_monthly = pd.read_csv(v.BASELINE / "budget_monthly.csv", index_col=0, parse_dates=True)
        cls.t1 = pd.read_csv(OUT / "table1_period_budget.csv", index_col=0)
        cls.scenarios = pd.read_csv(OUT / "coherent_budget_scenarios.csv")

    def test_all_old_hashes_preserved(self):
        v.verify_baseline()

    def test_v6_output_and_input_hashes(self):
        audit = json.loads((OUT / "audit.json").read_text())
        for relative, expected in audit["input_sha256"].items():
            self.assertEqual(b.sha(b.ROOT / relative), expected, relative)
        for relative, expected in audit["output_sha256"].items():
            self.assertEqual(b.sha(OUT / relative), expected, relative)

    def test_table1_independent_sum(self):
        for period, (start, end) in b.PERIODS.items():
            selected = self.monthly.loc[str(start):str(end), [c + "_km3_month" for c in b.CORE]]
            np.testing.assert_allclose(selected.sum().to_numpy()/(end-start+1), self.t1.loc[period], atol=7e-8, rtol=0)

    def test_core_identity_annual_and_monthly(self):
        for frame, suffix in ((self.monthly, "month"), (self.annual, "year")):
            get = lambda col: frame[col + "_km3_" + suffix]
            np.testing.assert_allclose(get("storage"), get("sea_pe") + get("river") + get("residual"), atol=7e-8, rtol=0)

    def test_only_kura_changes(self):
        changed = self.variants[k.PRIMARY] - self.master.inflow_kura_aras_km3_best.reindex(b.DATES)
        for col in ("storage_km3_month", "sea_pe_km3_month", "volga_km3_month"):
            np.testing.assert_array_equal(self.monthly[col], self.old_monthly[col])
        np.testing.assert_allclose(self.monthly.nonvolga_km3_month - self.old_monthly.nonvolga_km3_month, changed, atol=1e-8, rtol=0)
        np.testing.assert_allclose(self.monthly.residual_km3_month - self.old_monthly.residual_km3_month, -changed, atol=1e-8, rtol=0)

    def test_observations_preserved_and_extension_not_observed(self):
        np.testing.assert_array_equal(self.variants[k.PRIMARY].loc[:"2017"], self.master.grdc_kura_aras_surra_km3_month.reindex(b.DATES).loc[:"2017"])
        accounting = pd.read_csv(OUT / "kura_extension_source_accounting.csv", index_col=0, parse_dates=True)
        self.assertEqual(accounting.is_observed.sum(), 300)
        self.assertFalse(accounting.loc["2018":, "is_observed"].any())
        self.assertTrue(accounting.loc[:"2017"].filter(like="extension_km3_month").isna().all().all())

    def test_kura_native_station_conversion(self):
        import xarray as xr
        path = b.ROOT / "data/discharge/grdc_caspian_rivers_monthly/grdc_large_region_monthly.nc"
        with xr.open_dataset(path) as dataset:
            q = dataset.sel(id=6590700).runoff_mean.to_series().replace(-999., np.nan)
        q.index = q.index.to_period("M").to_timestamp()
        native = (q * q.index.days_in_month * 86400 / 1e9).reindex(self.master.index)
        np.testing.assert_allclose(native, self.master.grdc_kura_aras_surra_km3_month, equal_nan=True, atol=5.1e-7, rtol=0)

    def test_windows_and_v5_alternative_retained(self):
        self.assertEqual(set(self.params.support_year_count), {0, 5, 7, 10})
        np.testing.assert_allclose(self.variants["observations_unadjusted_extension"], self.master.inflow_kura_aras_km3_best.reindex(b.DATES), atol=1e-10, rtol=0)

    def test_scenario_count_identity_and_own_baseline(self):
        frame = self.scenarios
        self.assertEqual(frame.period.eq(b.DELTA).sum(), 30240)
        # Each exported quantity has 10 significant digits; four independent
        # roundings can contribute up to 1.2e-7 here. In-memory check is tighter.
        np.testing.assert_allclose(frame.storage, frame.sea_pe + frame.river + frame.residual, atol=1.2e-7, rtol=0)
        keys = ["storage_case", "pe_case", "volga_case", "nonvolga_case"]
        pivot = frame.pivot(index=keys, columns="period", values="residual")
        np.testing.assert_allclose(pivot[b.DELTA], pivot["2018-2024"] - pivot["1993-2002"], atol=1e-7, rtol=0)

    def test_all_v5_scenarios_are_in_v6(self):
        old = pd.read_csv(v.BASELINE / "coherent_budget_scenarios.csv")
        new = self.scenarios.loc[self.scenarios.nonvolga_case.str.contains("__kura_observations_unadjusted_extension__")].copy()
        new["nonvolga_case"] = new.nonvolga_case.str.replace("__kura_observations_unadjusted_extension", "", regex=False)
        keys = ["storage_case", "pe_case", "volga_case", "nonvolga_case", "period"]
        a, z = old.set_index(keys).sort_index(), new.set_index(keys).sort_index()
        self.assertTrue(a.index.equals(z.index))
        np.testing.assert_allclose(a[b.CORE], z[b.CORE], atol=1e-7, rtol=0)

    def test_table2b_welch_independent_calculation(self):
        stats = pd.read_csv(OUT / "table2b_interannual_sampling.csv").set_index("component")
        for comp in b.CORE:
            x = self.annual[comp + "_km3_year"].loc[1993:2002]
            y = self.annual[comp + "_km3_year"].loc[2018:2024]
            expected = (x.var(ddof=1)/10 + y.var(ddof=1)/7)**.5
            self.assertAlmostEqual(stats.loc[comp, "welch_se_km3_year"], expected, 7)

    def test_residual_and_driver_contrast_covariance(self):
        stats = pd.read_csv(OUT / "table2b_interannual_sampling.csv").set_index("component")
        cov = pd.read_csv(OUT / "sampling_covariance.csv")
        weights = np.array([1., -1., -1., -1.])
        cols = ["storage", "sea_pe", "volga", "nonvolga"]
        for lag, secol in ((0, "welch_se_km3_year"), (1, "hac1_se_km3_year"), (2, "hac2_se_km3_year")):
            matrix = cov.loc[cov.lag.eq(lag)].pivot(index="component_a", columns="component_b", values="covariance_of_change_km6_year2")
            expected = weights @ matrix.loc[cols, cols].to_numpy() @ weights
            self.assertAlmostEqual(stats.loc["residual", secol]**2, expected, 6)
            contrast = matrix.loc["volga", "volga"] + matrix.loc["sea_pe", "sea_pe"] - 2 * matrix.loc["volga", "sea_pe"]
            self.assertAlmostEqual(stats.loc["volga_minus_sea_pe", secol]**2, contrast, 6)

    def test_table2_and_2b_agree_without_summing_uncertainties(self):
        table = pd.read_csv(OUT / "table2_uncertainty_components.csv").set_index("component")
        stats = pd.read_csv(OUT / "table2b_interannual_sampling.csv").set_index("component")
        for label, component in (("Volga", "volga"), ("Kura observation-led extension", "kura"), ("Residual selected scenarios", "residual")):
            self.assertAlmostEqual(table.loc[label, "welch_se_km3_year"], stats.loc[component, "welch_se_km3_year"], 8)
        self.assertTrue(pd.isna(table.loc["Area effect on sea P-E", "welch_se_km3_year"]))

    def test_carry_forward_identical(self):
        audit = json.loads((OUT / "audit.json").read_text())
        for name in audit["carried_forward_unchanged"]:
            self.assertEqual(b.sha(OUT / name), b.sha(v.BASELINE / name), name)

    def test_source_hashes_and_nonadmission(self):
        manifest = json.loads((k.DATA / "source_manifest.json").read_text())
        for entry in manifest:
            if entry["status"] == "saved":
                self.assertEqual(b.sha(k.DATA / "sources" / entry["filename"]), entry["sha256"])
        checks = json.loads((OUT / "checks.json").read_text())
        self.assertTrue(checks["new_post2017_observations_not_claimed"])
        self.assertTrue(all(checks.values()))


if __name__ == "__main__":
    unittest.main()

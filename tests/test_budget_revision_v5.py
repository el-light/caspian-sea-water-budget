"""Independent checks for public Ural sources and v5 budget replacement."""
import calendar
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from docs.budget_revision import rebuild as b
from docs.budget_revision import ural_revision as u

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/budget_revision_20261104_v5"
V4 = ROOT / "output/budget_revision_20261104_v4"


class UralSourcesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs, cls.raw, cls.controls = u.load_observations()

    def test_exact_stations_and_calendar(self):
        self.assertEqual(set(self.raw.station_code), {19072, 19801})
        self.assertEqual(len(self.raw), 816)
        self.assertFalse(self.raw.duplicated(["station", "date"]).any())

    def test_conversion_includes_leap_days(self):
        for row in self.raw.itertuples():
            if not np.isfinite(row.discharge_m3_s):
                self.assertTrue(np.isnan(row.volume_km3))
                continue
            expected = row.discharge_m3_s * calendar.monthrange(row.year, row.month)[1] * 86400 / 1e9
            self.assertAlmostEqual(expected, row.volume_km3, 10)

    def test_source_controls(self):
        c = self.controls.set_index(["station", "year"]).printed_volume_km3
        self.assertEqual(c.loc[("kushum", 2022)], 4.95)
        self.assertEqual(c.loc[("kushum", 2024)], 16.4)
        self.assertEqual(c.loc[("makhambet", 2024)], 17.9)
        self.assertEqual(c.loc[("kushum", 1999)], 6.820)

    def test_monthly_gap_not_promoted_to_observed_annual(self):
        y = b.annual(self.obs["kushum"])
        self.assertTrue(np.isnan(y.loc[1999]))
        self.assertTrue(np.isnan(y.loc[2007]))
        self.assertEqual(y.loc[1993:2024].count(), 30)
        self.assertAlmostEqual(y.loc[1993:2000].mean(), 11.40382121142857, 8)

    def test_makhambet_unresolved_erratum_excluded_not_erased(self):
        self.assertTrue(self.obs["makhambet"].loc["2013"].isna().all())
        raw = self.raw.loc[self.raw.station.eq("makhambet") & self.raw.year.eq(2013)]
        self.assertEqual(raw.volume_km3.count(), 12)
        self.assertTrue(raw.flag.eq("unresolved_full_table_erratum_excluded").all())

    def test_model_recent_check_uses_all_seven_years(self):
        self.assertEqual(self.obs["kushum"].loc["2018":"2024"].count(), 84)
        self.assertAlmostEqual(b.annual(self.obs["kushum"]).loc[2018:2024].mean(), 6.57040896, 8)

    def test_dual_engine_check_matches_current_source_file(self):
        record = json.loads((u.DATA / "extraction_checks.json").read_text())
        self.assertEqual(record["source_csv_sha256"], b.sha(u.DATA / "monthly_observations.csv"))
        self.assertTrue(all(row["independent_pdf_engine_equal"] for row in record["pdf_checks"]))
        self.assertEqual(sum(row["monthly_rows"] for row in record["pdf_checks"]), 816)

    def test_archived_pdfs_are_pdf_and_hash_match(self):
        for row in json.loads((u.DATA / "source_manifest.json").read_text()):
            payload = (u.DATA / "sources" / row["filename"]).read_bytes()
            self.assertTrue(payload.startswith(b"%PDF-"))
            self.assertEqual(hashlib.sha256(payload).hexdigest(), row["sha256"])


class UralGapTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("1991-01-01", "2010-12-01", freq="MS")
        self.model = pd.Series(1., index=self.dates)
        self.obs = self.model * 2
        self.obs.loc["1999-02":"1999-04"] = np.nan

    def test_retains_values_and_uses_preceding_five_complete_years(self):
        result, params = u.extend(self.obs, self.model, self.dates)
        np.testing.assert_allclose(result, 2.)
        self.assertEqual(params.iloc[0].support_years, "1994,1995,1996,1997,1998")
        self.assertEqual(params.iloc[0].support_months, 60)
        self.assertEqual(params.iloc[0].factor, 2.)

    def test_future_values_never_calibrate_gap(self):
        a, _ = u.extend(self.obs, self.model, self.dates)
        self.obs.loc["2000":] = 1000.
        self.obs.loc["1999-05": "1999-12"] = 500.
        z, _ = u.extend(self.obs, self.model, self.dates)
        np.testing.assert_array_equal(a.loc["1999-02":"1999-04"], z.loc["1999-02":"1999-04"])

    def test_seasonal_window_not_calendar_adjacency(self):
        _, info = u.extend(self.obs, self.model, self.dates, mode="seasonal_prior5")
        self.assertEqual(info.iloc[0].support_months, 15)

    def test_unadjusted_only_changes_missing(self):
        result, _ = u.extend(self.obs, self.model, self.dates, mode="unadjusted")
        np.testing.assert_array_equal(result.loc[self.obs.notna()], self.obs.dropna())
        np.testing.assert_allclose(result.loc[self.obs.isna()], 1.)

    def test_insufficient_past_support_raises(self):
        self.obs.loc["1993-02"] = np.nan
        with self.assertRaises(ValueError):
            u.extend(self.obs, self.model, self.dates)

    def test_missing_predictor_cannot_be_zero_filled(self):
        self.model.loc["1999-03"] = np.nan
        with self.assertRaises(ValueError):
            u.extend(self.obs, self.model, self.dates)

    def test_duplicate_or_negative_input_rejected(self):
        with self.assertRaises(ValueError):
            u.extend(pd.concat([self.obs, self.obs.iloc[:1]]), self.model, self.dates)
        self.obs.iloc[0] = -1
        with self.assertRaises(ValueError):
            u.extend(self.obs, self.model, self.dates)


@unittest.skipUnless((OUT / "audit.json").exists(), "v5 not generated yet")
class BudgetV5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads((OUT / "audit.json").read_text())
        cls.monthly = pd.read_csv(OUT / "budget_monthly.csv", index_col=0, parse_dates=True)
        cls.ural = pd.read_csv(OUT / "ural_monthly_source_accounting.csv", index_col=0, parse_dates=True)
        cls.table = pd.read_csv(OUT / "table1_period_budget.csv", index_col=0)
        cls.scenarios = pd.read_csv(OUT / "coherent_budget_scenarios.csv")

    def test_all_hashes_and_v4_preserved(self):
        from docs.budget_revision.rebuild_v5 import verify_v4
        verify_v4()
        for name, digest in self.meta["input_sha256"].items():
            self.assertEqual(b.sha(ROOT/name), digest, name)
        for name, digest in self.meta["output_sha256"].items():
            self.assertEqual(b.sha(OUT/name), digest, name)

    def test_only_ural_changes_the_budget(self):
        old = pd.read_csv(V4 / "budget_monthly.csv", index_col=0, parse_dates=True)
        for col in ("storage_km3_month", "sea_pe_km3_month", "volga_km3_month"):
            np.testing.assert_array_equal(old[col], self.monthly[col])
        dq = self.ural.primary_km3_month-self.ural.frozen_v4_km3_month
        np.testing.assert_allclose(self.monthly.nonvolga_km3_month-old.nonvolga_km3_month, dq, atol=1e-7, rtol=0)
        np.testing.assert_allclose(self.monthly.residual_km3_month-old.residual_km3_month, -dq, atol=1e-7, rtol=0)

    def test_ural_primary_independent_gap_calculation(self):
        source = pd.read_csv(u.DATA / "monthly_observations.csv", parse_dates=["date"])
        obs = source.loc[source.station.eq("kushum")].set_index("date").volume_km3
        master = pd.read_csv(b.MASTER, index_col=0, parse_dates=True)
        paired = master[["runoff_ural_with_region_km3_proxy", "grdc_ural_kushum_km3_month"]].dropna()
        slope, offset = np.linalg.lstsq(np.c_[paired.iloc[:,0], np.ones(len(paired))], paired.iloc[:,1], rcond=None)[0]
        model = (master.runoff_ural_with_region_km3_proxy*slope+offset).clip(lower=0)
        expected = obs.reindex(self.ural.index).copy()
        for year, first, last in [(1999, 1994, 1998), (2007, 2002, 2006)]:
            ratio = obs.loc[str(first):str(last)].sum()/model.loc[str(first):str(last)].sum()
            missing = expected.index[(expected.index.year == year) & expected.isna()]
            expected.loc[missing] = model.loc[missing]*ratio
        np.testing.assert_allclose(expected, self.ural.primary_km3_month, atol=1e-8, rtol=0)

    def test_annual_and_period_aggregation(self):
        annual = pd.read_csv(OUT / "budget_annual.csv", index_col=0)
        for col in self.table:
            yy = self.monthly[col+"_km3_month"].groupby(self.monthly.index.year).sum()
            np.testing.assert_allclose(yy, annual[col+"_km3_year"], atol=2e-7, rtol=0)
            for period in self.table.index:
                first, last = map(int, period.split("-"))
                self.assertAlmostEqual(yy.loc[first:last].mean(), self.table.loc[period,col], 6)

    def test_coherent_scenarios_and_table2(self):
        s = self.scenarios
        keys = ["storage_case", "pe_case", "volga_case", "nonvolga_case"]
        self.assertEqual(len(s.drop_duplicates(keys)), 7560)
        for col in b.CORE:
            p = s.pivot(index=keys, columns="period", values=col)
            np.testing.assert_allclose(p[b.DELTA], p["2018-2024"]-p["1993-2002"], atol=2e-7, rtol=0)
        np.testing.assert_allclose(s.storage-s.sea_pe-s.river, s.residual, atol=2e-7, rtol=0)
        t2 = pd.read_csv(OUT / "table2_uncertainty_components.csv").set_index("component")
        delta = s.loc[s.period.eq(b.DELTA)]
        self.assertAlmostEqual(delta.residual.min(), t2.loc["Residual selected scenarios", "range_low_km3_year"], 7)
        self.assertAlmostEqual(delta.residual.max(), t2.loc["Residual selected scenarios", "range_high_km3_year"], 7)

    def test_recent_bootstrap_not_called_total_observation_error(self):
        unc = pd.read_csv(OUT / "uncertainty_by_period.csv")
        row = unc.loc[unc.period.eq("2018-2024") & unc.component.eq("Ural observation-led series")].iloc[0]
        self.assertLess(abs(row.conditional_standard_deviation_km3_year), 1e-10)
        self.assertIn("zero conditional SD is not zero uncertainty", row.interpretation)

    def test_gauge_ratio_can_exceed_one(self):
        f = pd.read_csv(OUT / "ural_gauge_comparison_annual.csv", index_col=0)
        self.assertGreater(f.loc[2024,"makhambet_over_kushum"], 1.)
        self.assertTrue(np.isnan(f.loc[2013,"makhambet"]))

    def test_no_raw_grdc_columns_and_all_checks(self):
        for path in OUT.glob("*.csv"):
            self.assertFalse(any("grdc_" in c.lower() for c in pd.read_csv(path, nrows=0).columns), path.name)
        self.assertTrue(all(json.loads((OUT / "checks.json").read_text()).values()))


if __name__ == "__main__":
    unittest.main()

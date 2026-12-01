import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import caspian_budget_integrity as integrity
import build_caspian_optimized_pipeline as pipeline
import analyze_caspian_component_drivers as drivers
import validate_water_balance_semantics as semantics


def synthetic_budget():
    idx = pd.date_range("1992-12-01", "2026-02-01", freq="MS", name="date")
    df = pd.DataFrame(1., index=idx, columns=integrity.INFLOW_COLUMNS)
    for c in integrity.INFLOW_COLUMNS:
        df[c.replace("_km3_best", "_source")] = "observed"
    return df.assign(caspian_volume_km3=100000.+np.arange(len(idx)),
                     caspian_storage_change_km3=1., caspian_level_cm=-2700., caspian_area_km2=400000.,
                     p_sea_km3=1., e_sea_km3=-3., pe_sea_km3=-2., e_sea_cm=-1.,
                     estimated_river_inflow_km3=8., estimated_nonvolga_inflow_km3=7.,
                     water_balance_residual_km3=-5.)


class StrictCalendarTests(unittest.TestCase):
    def test_unknown_is_not_zero(self):
        for values in ([], [np.nan], [1., np.nan]):
            self.assertTrue(np.isnan(integrity.strict_sum(pd.Series(values, dtype=float))))

    def test_zero_is_still_zero(self):
        self.assertEqual(integrity.strict_sum(pd.Series([0., 0.])), 0.)

    def test_infinity_and_text_rejected(self):
        for values in ([1., np.inf], [1., "bad"]):
            with self.assertRaises(ValueError):
                integrity.strict_sum(pd.Series(values))

    def test_missing_row_preserves_duration(self):
        df = synthetic_budget().drop(pd.Timestamp("2000-06-01"))
        sub = integrity.period_frame(df, "2000-01-01", "2000-12-01")
        self.assertEqual(len(sub), 12)
        self.assertTrue(sub.loc["2000-06-01"].isna().all())

    def test_invalid_month_index_rejected(self):
        idx = pd.date_range("2000-01-01", periods=12, freq="MS")
        for bad in (idx[::-1], idx.append(idx[:1]), idx + pd.Timedelta(days=1)):
            with self.assertRaises(ValueError):
                integrity.validate_months(bad)

    def test_annual_duplicate_does_not_fake_complete_year(self):
        df = synthetic_budget().iloc[:11]
        with self.assertRaises(ValueError):
            drivers.annual_summary(pd.concat([df, df.iloc[-1:]]))

    def test_annual_columns_unique(self):
        self.assertTrue(drivers.annual_summary(synthetic_budget()).columns.is_unique)

    def test_fixed_epoch_denominator(self):
        df = synthetic_budget().drop(pd.Timestamp("2000-06-01"))
        summary = drivers.build_period_component_summary(df).iloc[0]
        self.assertEqual(summary.years, 10.)
        self.assertTrue(np.isnan(summary.river_inflow_km3_year))
        built = pipeline.build_period_attribution(df).iloc[0]
        self.assertEqual(built.months, 120)
        self.assertTrue(np.isnan(built.river_inflow_km3_sum))


class MissingBudgetTests(unittest.TestCase):
    def missing(self, absent_column=False):
        df = synthetic_budget()
        df["inflow_sefirdroor_km3_best"] = np.nan
        df[["estimated_river_inflow_km3", "estimated_nonvolga_inflow_km3", "water_balance_residual_km3"]] = np.nan
        return df.drop(columns="inflow_sefirdroor_km3_best") if absent_column else df

    def test_period_components_unknown_not_zero(self):
        for absent in (False, True):
            got = semantics.period_components(self.missing(absent))
            self.assertTrue(got[["river_inflow_km3_year", "nonvolga_inflow_km3_year", "residual_km3_year"]].isna().all().all())
            self.assertTrue(got.volga_inflow_km3_year.eq(12.).all())

    def test_missing_volga_not_zero(self):
        df = synthetic_budget().drop(columns="inflow_volga_km3_best")
        self.assertTrue(semantics.period_components(df).volga_inflow_km3_year.isna().all())

    def test_explicit_exclusion_separate_scenario(self):
        got = semantics.period_components(self.missing(True), {"sefirdroor"})
        self.assertTrue(got.river_inflow_km3_year.eq(84.).all())

    def test_required_null_columns_retained(self):
        df = self.missing().assign(unused_empty=np.nan)
        got, removed = pipeline.drop_all_null_columns(df)
        self.assertIn("inflow_sefirdroor_km3_best", got)
        self.assertIn("water_balance_residual_km3", got)
        self.assertEqual(removed, ["unused_empty"])

    def test_qc_counts_eight_even_when_column_absent(self):
        for absent in (False, True):
            qc = pipeline.build_qc_report(self.missing(absent), pd.DataFrame({"volume_km3": [1., 2.]})).set_index("check")
            self.assertEqual(qc.loc["inflow_basin_coverage_complete", "status"], "fail")
            self.assertEqual(qc.loc["inflow_basin_coverage_complete", "value"], "min_basins=7/8")

    def test_qc_cannot_ignore_missing_month(self):
        df = synthetic_budget().drop(pd.Timestamp("2000-06-01"))
        qc = pipeline.build_qc_report(df, pd.DataFrame({"volume_km3": [1., 2.]})).set_index("check")
        self.assertEqual(qc.loc["inflow_basin_coverage_complete", "value"], "min_basins=0/8")

    def test_storage_qc_allows_csv_rounding_not_real_discrepancy(self):
        df = synthetic_budget()
        df.iloc[20, df.columns.get_loc("caspian_storage_change_km3")] += 1.00001e-6
        qc = pipeline.build_qc_report(df, pd.DataFrame({"volume_km3": [1., 2.]})).set_index("check")
        self.assertEqual(qc.loc["storage_change_matches_volume_diff", "status"], "pass")
        df.iloc[20, df.columns.get_loc("caspian_storage_change_km3")] += 1e-4
        qc = pipeline.build_qc_report(df, pd.DataFrame({"volume_km3": [1., 2.]})).set_index("check")
        self.assertEqual(qc.loc["storage_change_matches_volume_diff", "status"], "fail")

    def test_composition_does_not_label_partial_total_complete(self):
        for absent in (False, True):
            comp = drivers.build_inflow_source_composition(self.missing(absent))
            agg = comp.loc[comp.record_type.eq("aggregate")]
            self.assertTrue(agg.total_inflow_km3.isna().all())
            self.assertTrue(agg.status.eq("incomplete_inflow").all())
            self.assertTrue(agg.missing_fraction.eq(1/8).all())
            self.assertTrue(agg.observed_fraction.isna().all())
            self.assertEqual(agg.iloc[0].known_subtotal_km3, 7*120.)
            self.assertTrue(agg.missing_inflow_km3.isna().all())

    def test_two_composition_paths_agree(self):
        df = self.missing(True)
        _, aggregate, _ = semantics.build_inflow_source_composition(df)
        direct = drivers.build_inflow_source_composition(df)
        pd.testing.assert_frame_equal(aggregate.reset_index(drop=True),
                                      direct.loc[direct.record_type.eq("aggregate")].reset_index(drop=True))

    def test_known_value_without_source_distinguished_from_missing_flux(self):
        df = synthetic_budget().drop(columns="inflow_sefirdroor_source")
        comp = drivers.build_inflow_source_composition(df)
        agg = comp.loc[comp.record_type.eq("aggregate")].iloc[0]
        self.assertEqual(agg.status, "unclassified_source")
        self.assertEqual(agg.total_inflow_km3, 8*120.)
        self.assertEqual(agg.missing_value_months, 0)
        self.assertEqual(agg.unclassified_value_months, 120)
        self.assertTrue(np.isnan(agg.observed_fraction))

    def test_complete_zero_inflow_not_missing(self):
        df = synthetic_budget()
        df[list(integrity.INFLOW_COLUMNS)] = 0.
        agg = drivers.build_inflow_source_composition(df).query("record_type == 'aggregate'")
        self.assertTrue(agg.total_inflow_km3.eq(0.).all())
        self.assertTrue(agg.status.eq("ok").all())
        self.assertTrue(agg.observed_fraction.isna().all())  # undefined 0/0

    def test_unavailable_direction_and_rank(self):
        df = self.missing()
        got = drivers.build_waterfall(drivers.build_period_component_summary(df))
        self.assertTrue(got.loc[got.component.isin(["nonvolga_inflow", "residual"]), "direction"].eq("unavailable").all())
        _, ranks, _, _ = semantics.build_raw_proxy_sensitivity(df)
        self.assertTrue(ranks.loc[ranks.delta_km3_year.isna(), "rank"].isna().all())
        self.assertEqual(integrity.delta_direction(0.), "unchanged")

    def test_incomplete_nonvolga_plot_not_partial_sum(self):
        captured = []
        with patch.object(drivers, "savefig", side_effect=lambda fig, *_: captured.append(fig)):
            drivers.plot_river_inflow_breakdown(self.missing(True))
        fig = captured[0]
        line = [line for line in fig.axes[1].lines if line.get_label().startswith("Non-Volga")][0]
        self.assertTrue(np.isnan(line.get_ydata()).all())
        drivers.plt.close(fig)

    def test_validation_complete_case(self):
        df = synthetic_budget()
        out = drivers.validate_components(df, drivers.build_period_component_summary(df), pipeline.build_period_attribution(df)).set_index("check")
        self.assertTrue(out.status.eq("pass").all())

    def test_matching_unknowns_not_verified(self):
        df = self.missing()
        out = drivers.validate_components(df, drivers.build_period_component_summary(df), pipeline.build_period_attribution(df)).set_index("check")
        self.assertEqual(out.loc["period_summary_reproduces_builder", "status"], "not_evaluable")
        self.assertEqual(out.loc["complete_budget_available", "status"], "not_evaluable")

    def test_old_finite_vs_new_unknown_fails(self):
        df = self.missing()
        with self.assertRaises(RuntimeError):
            drivers.validate_components(df, drivers.build_period_component_summary(df), pipeline.build_period_attribution(synthetic_budget()))

    def test_missing_period_or_column_or_duplicate_fails(self):
        df = synthetic_budget()
        old = pipeline.build_period_attribution(df)
        new = drivers.build_period_component_summary(df)
        for bad in (old.iloc[1:], old.drop(columns="river_inflow_km3_sum"), pd.concat([old, old.iloc[:1]])):
            with self.assertRaises(RuntimeError):
                drivers.validate_components(df, new, bad)

    def test_bad_duration_fails(self):
        df = synthetic_budget()
        new = drivers.build_period_component_summary(df)
        new.loc[0, "years"] = 119/12
        with self.assertRaises(RuntimeError):
            drivers.validate_components(df, new, pipeline.build_period_attribution(df))


class ComponentAndTimingTests(unittest.TestCase):
    def test_runoff_requires_both_components(self):
        idx = pd.date_range("2000-01-01", periods=3, freq="MS")
        df = pd.DataFrame({"surface_runoff_volga_mm": [1., np.nan, 0.],
                           "subsurface_runoff_volga_mm": [2., 2., 0.]}, index=idx)
        out = pipeline.derive_common_physical_features(df, 1., {"volga": 1000.})
        np.testing.assert_allclose(out.runoff_volga_mm, [3., np.nan, 0.], equal_nan=True)
        partial = df.drop(columns="subsurface_runoff_volga_mm").assign(runoff_volga_mm=999.)
        self.assertTrue(pipeline.derive_common_physical_features(partial, 1., {"volga": 1000.}).runoff_volga_mm.isna().all())

    def test_soil_index_requires_all_four_layers(self):
        df = pd.DataFrame({f"soil_moisture_volga_l{i}": [1., 0.] for i in range(1, 5)},
                          index=pd.date_range("2000-01-01", periods=2, freq="MS"))
        df.iloc[0, 0] = np.nan
        got = pipeline.derive_common_physical_features(df, 1., {"volga": 1000.})
        np.testing.assert_allclose(got.soil_moisture_volga_total, [np.nan, 0.], equal_nan=True)

    def test_only_isolated_gap_filled(self):
        s = pd.Series([1., np.nan, 4., np.nan, np.nan, 8., np.nan], index=pd.date_range("2000-01-01", periods=7, freq="MS"))
        got = integrity.fill_isolated_monthly_gaps(s)
        self.assertAlmostEqual(got.iloc[1], 1+3*31/60)
        self.assertTrue(got.iloc[[3, 4, 6]].isna().all())

    def test_absent_month_cannot_make_false_isolated_gap(self):
        s = pd.Series([1., np.nan, 4.], index=pd.to_datetime(["2000-01-01", "2000-03-01", "2000-04-01"]))
        self.assertTrue(np.isnan(integrity.fill_isolated_monthly_gaps(s).iloc[1]))

    def test_boundary_interpolation_linear_time_and_leap_year(self):
        idx = pd.date_range("1999-12-01", "2000-04-01", freq="MS")
        midpoints = idx + pd.to_timedelta(idx.days_in_month/2, unit="D")
        s = pd.Series((midpoints-idx[0]).total_seconds()/86400, index=idx)
        out = integrity.calendar_boundary_storage(s)
        np.testing.assert_allclose(out.calendar_storage_sensitivity_km3.iloc[1:-1], [31., 29., 31.])
        self.assertTrue(np.isnan(out.calendar_storage_sensitivity_km3.iloc[0]))
        self.assertTrue(np.isnan(out.calendar_storage_sensitivity_km3.iloc[-1]))

    def test_boundary_storage_does_not_bridge_gap(self):
        s = pd.Series(np.arange(6, dtype=float), index=pd.date_range("2000-01-01", periods=6, freq="MS"))
        s.iloc[2] = np.nan
        out = integrity.calendar_boundary_storage(s)
        self.assertTrue(out.calendar_storage_sensitivity_km3.iloc[1:4].isna().all())


if __name__ == "__main__":
    unittest.main()

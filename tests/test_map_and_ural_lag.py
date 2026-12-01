"""Presentation-domain identities and isolated Ural lag sensitivity."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from caspian_pipeline_config import BALANCE_BASIN_KEYS
from docs.budget_revision import rebuild as b
from docs.budget_revision import make_study_area_map as mapping
from docs.budget_revision import ural_lag_diagnostic as lag
from docs.budget_revision import ural_revision as u

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/ural_lag_check_20261107"
MAP = ROOT / "output/study_area_map_20261107"


class MapTests(unittest.TestCase):
    def test_only_eight_budget_domains(self):
        keys = [r[0] for r in mapping.DOMAINS]
        self.assertEqual(len(keys), 8)
        self.assertEqual(set(keys), set(BALANCE_BASIN_KEYS))
        self.assertNotIn("ural", keys)
        self.assertNotIn("kura", keys)

    def test_kushum_is_one_gauge_with_two_source_ids(self):
        rows = mapping.station_metadata()
        self.assertEqual(len(rows), 9)
        self.assertFalse(rows.duplicated(["longitude_deg_e", "latitude_deg_n"]).any())
        kushum = rows.loc[rows.grdc_id.eq("2319200")]
        self.assertEqual(len(kushum), 1)
        self.assertEqual(kushum.iloc[0].kazhydromet_id, "19072")
        self.assertEqual(rows.loc[rows.grdc_id.eq("2919100"), "role"].iloc[0], "historical")

    def test_makhambet_published_hydropost_not_town_coordinates(self):
        row = mapping.station_metadata().query("map_number == 4").iloc[0]
        self.assertAlmostEqual(row.latitude_deg_n, 47.671708333333, 10)
        self.assertAlmostEqual(row.longitude_deg_e, 51.579969444444, 10)
        self.assertEqual(row.kazhydromet_id, "19801")
        self.assertIn("p. 32", row.coordinate_source)
        self.assertEqual(b.sha(mapping.COORDINATE_PAPER),
                         "38ab605c3e1272738d6b3eb8a528bee13dd13b11ea0e85869de223c81b8dfb85")

    def test_coastal_aggregates_are_not_claimed_as_gauge_catchments(self):
        layers, info = mapping.load_domains()
        coastal = set(info.loc[info.coastal_aggregate_features.gt(0), "key"])
        self.assertEqual(coastal, {"ural_with_region", "sulak", "emba", "atrek"})
        self.assertTrue(info.set_index("key").loc[list(coastal)].legend_label.str.endswith("*").all())
        self.assertTrue(layers["sulak"].COAST.eq(1).all())

    def test_final_map_manifest_and_no_label_collision(self):
        audit = json.loads((MAP / "audit.json").read_text())
        self.assertEqual(audit["domain_count"], 8)
        self.assertEqual(audit["station_count"], 9)
        self.assertEqual(audit["station_label_overlaps"], [])
        self.assertEqual(audit["station_text_boxes"], 9)
        for name, expected in audit["output_sha256"].items():
            self.assertEqual(b.sha(MAP / name), expected)
        for name, expected in audit["input_sha256"].items():
            self.assertEqual(b.sha(ROOT / name), expected)


class LagUnitTests(unittest.TestCase):
    def test_volume_scores(self):
        value = lag.scores([1, 3, 5], [2, 4, 6])
        self.assertEqual(value["n"], 3)
        self.assertEqual(value["rmse_km3"], 1)
        self.assertEqual(value["bias_km3"], 1)
        self.assertAlmostEqual(value["nse"], 0.625)

    def test_artificial_gaps_use_preceding_years_not_hidden_or_future_flow(self):
        dates = pd.date_range("1991-01-01", "2000-12-01", freq="MS")
        model = pd.Series(1., index=dates)
        observations = 2 * model
        first = lag.artificial_gaps(observations, {0: model})
        observations.loc["1999-01-01":] = 800
        second = lag.artificial_gaps(observations, {0: model})
        a = first.query("year == 1999").set_index("season")
        z = second.query("year == 1999").set_index("season")
        np.testing.assert_array_equal(a.estimated_three_month_km3, z.estimated_three_month_km3)
        np.testing.assert_array_equal(a.adjustment_factor, z.adjustment_factor)
        self.assertTrue(a.support_years.eq("1994,1995,1996,1997,1998").all())


class LagOutputTests(unittest.TestCase):
    def test_published_months_and_recent_period_unchanged(self):
        frame = pd.read_csv(OUT / "monthly.csv", parse_dates=["date"]).set_index("date")
        observed = u.load_observations()[0]["kushum"].reindex(frame.index)
        self.assertEqual(observed.count(), 378)
        self.assertEqual(frame.is_gap.sum(), 6)
        for column in ("lag0_budget_km3_month", "lag1_budget_km3_month"):
            np.testing.assert_allclose(frame.loc[observed.notna(), column], observed.dropna(), atol=1e-10)
        np.testing.assert_array_equal(frame.loc["2018":"2024", "lag0_budget_km3_month"],
                                      frame.loc["2018":"2024", "lag1_budget_km3_month"])

    def test_expected_calibration_and_gap_values(self):
        fits = pd.read_csv(OUT / "calibration.csv")
        available = fits.loc[fits.scope.eq("available historical overlap")].set_index("lag_months")
        self.assertEqual(available.loc[0, "n_months"], 120)
        self.assertEqual(available.loc[1, "n_months"], 119)
        self.assertAlmostEqual(available.loc[0, "training_nse"], 0.421866380484, 10)
        self.assertAlmostEqual(available.loc[1, "training_nse"], 0.772315979290, 10)
        params = pd.read_csv(OUT / "actual_gap_parameters.csv").set_index(["gap_year", "lag_months"])
        self.assertAlmostEqual(params.loc[(1999, 0), "filled_volume_km3"], 2.969400, 5)
        self.assertAlmostEqual(params.loc[(1999, 1), "filled_volume_km3"], 0.606241, 5)

    def test_budget_effect_conserves_residual_identity(self):
        frame = pd.read_csv(OUT / "budget_effects.csv")
        pivot = frame.pivot(index="period", columns="component", values="difference_km3_year")
        np.testing.assert_allclose(pivot.river, pivot.nonvolga, atol=1e-11)
        np.testing.assert_allclose(pivot.residual, -pivot.river, atol=1e-11)
        self.assertAlmostEqual(pivot.loc[b.DELTA, "residual"], -0.236315918, 8)
        self.assertEqual(pivot.loc["2018-2024", "residual"], 0)

    def test_artificial_block_scores_recomputed(self):
        rows = pd.read_csv(OUT / "artificial_gap_predictions.csv")
        saved = pd.read_csv(OUT / "artificial_gap_scores.csv").set_index(["season", "lag_months"])
        self.assertEqual(len(rows), 108)
        for key, part in rows.groupby(["season", "lag_months"]):
            self.assertEqual(len(part), 27)
            self.assertFalse(part.year.isin([1999, 2007]).any())
            for row in part.itertuples():
                self.assertLess(max(map(int, row.support_years.split(","))), row.year)
            error = part.estimated_three_month_km3 - part.observed_three_month_km3
            self.assertAlmostEqual(np.sqrt((error ** 2).mean()), saved.loc[key, "rmse_km3"], 9)
            self.assertAlmostEqual(error.mean(), saved.loc[key, "bias_km3"], 9)

    def test_diagnostic_manifest_matches_files_and_retains_scenario_scope(self):
        audit = json.loads((OUT / "audit.json").read_text())
        self.assertFalse(audit["budget_changed"])
        self.assertTrue(audit["protected_v6_verified_before_and_after"])
        self.assertEqual(audit["gap_months"], 6)
        for name, digest in audit["output_sha256"].items():
            self.assertEqual(b.sha(OUT / name), digest)
        for name, digest in audit["input_sha256"].items():
            self.assertEqual(b.sha(ROOT / name), digest)
        self.assertIn("not** among the original 360", (OUT / "REPORT.md").read_text())


if __name__ == "__main__":
    unittest.main()

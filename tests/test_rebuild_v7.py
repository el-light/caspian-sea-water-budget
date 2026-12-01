"""Calendar-aligned storage (v7): boundary arithmetic and the frozen v7 output."""
import json
import os
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from docs.budget_revision import rebuild as b
from docs.budget_revision import rebuild_v7 as v
from docs.budget_revision.relabel_v6_figures import check_manifest

OUT = Path(os.environ.get("CASPIAN_V7_TEST_OUTPUT", str(b.ROOT / "output/budget_revision_20261107_v7")))


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        months = pd.date_range("1992-12-01", "2025-01-01", freq="MS")
        self.h = pd.Series(np.sin(np.arange(len(months))) + np.arange(len(months)) * .01, index=months)

    def test_boundary_is_mean_of_adjacent_months(self):
        edge = v.boundary_levels(self.h)
        self.assertEqual(len(edge), 385)
        self.assertAlmostEqual(edge["1993-01-01"], (self.h["1992-12-01"] + self.h["1993-01-01"]) / 2)
        self.assertAlmostEqual(edge["2025-01-01"], (self.h["2024-12-01"] + self.h["2025-01-01"]) / 2)

    def test_missing_neighbour_is_an_error(self):
        with self.assertRaises(ValueError):
            v.boundary_levels(self.h.drop(pd.Timestamp("2025-01-01")))

    def test_monthly_changes_share_boundaries_and_telescope(self):
        volume = v.boundary_levels(self.h) * 3.
        change = v.aligned_change(volume)
        self.assertTrue(change.index.equals(b.DATES))
        for label, (a, z) in b.PERIODS.items():
            ends = volume[pd.Timestamp(f"{z + 1}-01-01")] - volume[pd.Timestamp(f"{a}-01-01")]
            self.assertAlmostEqual(b.period_values(change)[label], ends / (z - a + 1))

    def test_linear_volume_gives_centred_difference(self):
        change = v.aligned_change(v.boundary_levels(self.h))
        centred = (self.h.shift(-1) - self.h.shift(1)) / 2
        np.testing.assert_allclose(change, centred.reindex(b.DATES), atol=1e-12)


@unittest.skipUnless((OUT / "audit.json").exists(), "v7 output not present")
class OutputTests(unittest.TestCase):
    def test_manifest_and_checks(self):
        check_manifest(OUT)
        self.assertTrue(all(json.loads((OUT / "checks.json").read_text()).values()))

    def test_only_storage_and_residual_change(self):
        c = pd.read_csv(OUT / "v6_v7_component_comparison.csv")
        moved = c.loc[c.v7_minus_v6_km3_year.abs() > 1e-9, "component"].unique()
        self.assertEqual(set(moved), {"storage", "residual"})
        s, r = (c.query("component == @x").set_index("period").v7_minus_v6_km3_year for x in ("storage", "residual"))
        np.testing.assert_allclose(s, r, atol=1e-9)

    def test_main_contrast_matches_both_earlier_diagnostics(self):
        d = pd.read_csv(OUT / "period_changes.csv", index_col=0).loc[b.DELTA]
        claude = pd.read_csv(v.DIAGNOSTIC / "period_values.csv", index_col=0).loc[b.DELTA, "storage_end_of_month_km3_year"]
        codex = json.loads((v.AUDIT / "period_results.json").read_text())["storage_adjacent_month_mean_level"]["change"]
        np.testing.assert_allclose([d.storage, d.storage], [claude, codex], atol=1e-6)

    def test_timing_alternatives(self):
        t = pd.read_csv(OUT / "storage_timing_alternatives.csv").query("period == @b.DELTA").set_index("method")
        v6 = pd.read_csv(v.V6 / "period_changes.csv", index_col=0).loc[b.DELTA]
        np.testing.assert_allclose(t.loc["v6_monthly_mean_states", ["storage_km3_year", "residual_km3_year"]].astype(float),
                                   v6[["storage", "residual"]].astype(float), atol=1e-7)
        self.assertEqual(len(t), 4)

    def test_interpolated_month_flags(self):
        bnd = pd.read_csv(OUT / "storage_boundaries.csv", index_col=0, parse_dates=True)
        flagged = list(bnd.index[bnd.uses_interpolated_month])
        self.assertEqual(flagged, [pd.Timestamp("2021-01-01"), pd.Timestamp("2021-02-01")])

    def test_scenario_count(self):
        s = pd.read_csv(OUT / "coherent_budget_scenarios.csv")
        self.assertEqual(int(s.period.eq(b.DELTA).sum()), 30240)


if __name__ == "__main__":
    unittest.main()

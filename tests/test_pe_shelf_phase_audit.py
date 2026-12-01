"""Small analytical fixtures and saved independent shelf/timing audit checks."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from docs.budget_revision import audit_pe_shelf_phase as a

OUT = Path(__file__).resolve().parents[1] / "output/pe_shelf_phase_audit_20261107"


def read(name):
    return json.loads((OUT / name).read_text())


class AnalyticalChecks(unittest.TestCase):
    def test_exact_pixel_volume(self):
        volume = a.exact_volume_function(np.array([-5., -3., 0.]), np.array([2., 3., 7.]))
        np.testing.assert_allclose(volume([-6., -4., -2., 1.]), [0., .002, .009, .031])

    def test_volume_derivative_is_wet_area(self):
        volume = a.exact_volume_function(np.array([-5., -3., 0.]), np.array([2., 3., 7.]))
        self.assertAlmostEqual((volume(-2.4) - volume(-2.6)) / .2, .005)

    def test_constant_monthly_flux_converts_to_annual(self):
        result = a.epoch_values(pd.Series(2., index=a.DATES))
        self.assertEqual(result["1993-2002"], 24.)
        self.assertEqual(result["change"], 0.)

    def test_missing_month_not_silently_summed(self):
        with self.assertRaises(AssertionError):
            a.epoch_values(pd.Series(2., index=a.DATES[1:]))

    def test_welch_se_constant_is_zero(self):
        self.assertEqual(a.welch_se(pd.Series(2., index=a.DATES)), 0.)


class SavedIndependentChecks(unittest.TestCase):
    def test_cell_flux_and_area_match(self):
        c = read("checks.json")["spatial"]
        self.assertLess(c["max_flux_difference_from_claude_km3_month"], 1e-5)
        self.assertLess(c["max_area_difference_from_v6_km2"], .01)

    def test_all_boundary_rates_telescope(self):
        checks = read("checks.json")["storage"]["endpoint_checks"]
        results = read("period_results.json")
        for label, methods in checks.items():
            for method, values in methods.items():
                self.assertAlmostEqual(values["rate_km3_year"], results["storage_" + method][label], places=8)

    def test_joint_residual_has_correct_signs(self):
        r = read("period_results.json")
        change = lambda name: r[name]["change"]
        expected = (change("residual_v6") + change("storage_adjacent_month_mean_level")
                    - change("storage_v6") - change("pe_cell_wet_area") + change("pe_v6"))
        self.assertAlmostEqual(expected, change("residual_joint_adjacent_mean_and_cell_pe"), places=7)

    def test_interpolation_is_not_mislabeled_validation(self):
        info = read("interpretation.json")
        self.assertTrue(info["raw_interpolation_is_sensitivity_not_ground_truth"])
        self.assertTrue(info["new_cases_are_outside_frozen_30240_scenarios"])
        self.assertTrue(info["sampling_se_does_not_bound_systematic_timing_error"])

    def test_raw_data_gap_and_frozen_files_recorded(self):
        self.assertGreater(read("checks.json")["storage"]["raw_interpolation_max_bracket_days"], 60.)
        self.assertTrue(read("audit.json")["v6_and_manuscript_unchanged"])


if __name__ == "__main__":
    unittest.main()

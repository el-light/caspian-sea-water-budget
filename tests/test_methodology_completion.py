"""Adversarial checks: plausible numbers alone must not validate observations."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import caspian_observation_admission as intake
import reproduce_prepared_inputs
import verify_methodology

ROOT = Path(__file__).resolve().parents[1]


class ObservationAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"year": "2023", "value": "6650", "quality": "observed"}]
        self.meta = {
            "station_id": "6977100", "quantity": "river_discharge",
            "flow_definition": "actual_regulated", "year_definition": "calendar",
            "revision_status": "final", "identity_checked": True,
            "extraction": "provider_numeric", "units": "m3/s",
            "aggregation": "time_weighted_annual_mean",
            "source_url": "https://example.org/synthetic-test-fixture-not-real-evidence",
            "data_evidence": {"path": "synthetic.csv", "sha256": "a" * 64},
            "metadata_evidence": {"path": "synthetic_metadata.txt", "sha256": "a" * 64},
        }

    def admit(self, rows=None, metadata=None, **kwargs):
        # No files are created/deleted. Mocks isolate arithmetic/schema behavior.
        with patch.object(Path, "is_file", return_value=True), \
                patch.object(intake, "file_sha256", return_value="a" * 64):
            return intake.admit_annual_observations(
                self.rows if rows is None else rows,
                self.meta if metadata is None else metadata, ROOT, **kwargs)

    def test_calendar_volume_conversion_and_missing_years(self):
        result = self.admit()
        self.assertAlmostEqual(result["annual_km3"][2023], 209.7144)
        self.assertFalse(result["declared_period_complete"])
        self.assertEqual(len(result["missing_years"]), 14)
        self.assertIn("not_a_validation_result", result["status"])

    def test_leap_year_conversion(self):
        result = self.admit([{"year": "2024", "value": "1", "quality": "observed"}])
        self.assertAlmostEqual(result["annual_km3"][2024], 366 * 86400 / 1e9)

    def test_true_zero_is_observed(self):
        result = self.admit([{"year": "2023", "value": "0", "quality": "observed"}])
        self.assertEqual(result["annual_km3"][2023], 0)

    def test_volume_not_converted_twice(self):
        self.meta.update(units="km3/year", aggregation="calendar_annual_volume")
        self.assertEqual(self.admit()["annual_km3"][2023], 6650)

    def test_whole_period_requires_every_year(self):
        rows = [{"year": str(y), "value": "1", "quality": "observed"} for y in range(2011, 2026)]
        self.assertTrue(self.admit(rows)["declared_period_complete"])

    def test_wrong_station(self):
        self.meta["station_id"] = "different_delta_gauge"
        with self.assertRaises(intake.IneligibleObservations):
            self.admit()

    def test_reservoir_inflow_not_release(self):
        self.meta["quantity"] = "reservoir_inflow"
        with self.assertRaises(intake.IneligibleObservations):
            self.admit()

    def test_naturalized_not_actual_flow(self):
        self.meta["flow_definition"] = "naturalized"
        with self.assertRaises(intake.IneligibleObservations):
            self.admit()

    def test_hydrological_year_not_calendar(self):
        self.meta["year_definition"] = "hydrological"
        with self.assertRaises(intake.IneligibleObservations):
            self.admit()

    def test_digitized_not_original_observation(self):
        self.meta["extraction"] = "digitized_figure"
        with self.assertRaises(intake.IneligibleObservations):
            self.admit()

    def test_numeric_table_needs_visual_check(self):
        self.meta["extraction"] = "published_numeric_table"
        with self.assertRaises(intake.IneligibleObservations):
            self.admit()
        self.meta["table_visually_checked"] = True
        self.assertEqual(len(self.admit()["annual_km3"]), 1)

    def test_unknown_or_provisional_revision(self):
        for status in ("provisional", "unknown", None):
            with self.subTest(status=status):
                self.meta["revision_status"] = status
                with self.assertRaises(intake.IneligibleObservations):
                    self.admit()

    def test_identity_must_be_checked_boolean(self):
        for value in ("true", False, 1, None):
            with self.subTest(value=value):
                self.meta["identity_checked"] = value
                with self.assertRaises(intake.IneligibleObservations):
                    self.admit()

    def test_units_and_aggregation(self):
        for update in ({"units": "litres"}, {"aggregation": "monthly_mean_unweighted"}):
            with self.subTest(update=update):
                meta = {**self.meta, **update}
                with self.assertRaises(intake.IneligibleObservations):
                    self.admit(metadata=meta)

    def test_duplicate_year(self):
        with self.assertRaises(intake.IneligibleObservations):
            self.admit(self.rows * 2)

    def test_missing_negative_and_nonfinite_values(self):
        for value in ("", None, "NaN", "inf", "-1", "missing"):
            with self.subTest(value=value):
                with self.assertRaises(intake.IneligibleObservations):
                    self.admit([{"year": "2023", "value": value, "quality": "observed"}])

    def test_only_explicit_observations(self):
        for quality in ("interpolated", "estimated", None):
            with self.subTest(quality=quality):
                with self.assertRaises(intake.IneligibleObservations):
                    self.admit([{"year": "2023", "value": "1", "quality": quality}])

    def test_no_training_or_outside_test_years(self):
        for year in ("2010", "2026", "2021/22", "2023.0", ""):
            with self.subTest(year=year):
                with self.assertRaises(intake.IneligibleObservations):
                    self.admit([{"year": year, "value": "1", "quality": "observed"}])

    def test_test_window_cannot_include_training(self):
        with self.assertRaises(intake.IneligibleObservations):
            self.admit(first_year=2010)

    def test_empty_rows(self):
        with self.assertRaises(intake.IneligibleObservations):
            self.admit([])

    def test_archive_and_metadata_required(self):
        for key in ("data_evidence", "metadata_evidence", "source_url"):
            with self.subTest(key=key):
                meta = copy.deepcopy(self.meta)
                del meta[key]
                with self.assertRaises(intake.IneligibleObservations):
                    self.admit(metadata=meta)

    def test_checksum_mismatch(self):
        self.meta["data_evidence"]["sha256"] = "b" * 64
        with self.assertRaises(intake.IneligibleObservations):
            self.admit()

    def test_archive_must_be_inside_project(self):
        self.meta["data_evidence"]["path"] = "../outside.csv"
        with self.assertRaises(intake.IneligibleObservations):
            self.admit()


class CompleteEpochTests(unittest.TestCase):
    def setUp(self):
        self.s = pd.Series(1., index=pd.date_range("2011-01-01", "2013-12-01", freq="MS"))

    def test_complete_epoch(self):
        self.assertEqual(intake.complete_epoch_annual_volumes(self.s, 2011, 2013).tolist(), [12.] * 3)

    def test_whole_missing_year_cannot_shorten_epoch(self):
        sub = self.s[self.s.index.year != 2012]
        with self.assertRaisesRegex(ValueError, "2012"):
            intake.complete_epoch_annual_volumes(sub, 2011, 2013)

    def test_missing_month_or_nan_rejected(self):
        for series in (self.s.drop(self.s.index[0]), self.s.mask(self.s.index.month == 2)):
            with self.subTest(series=series.size):
                with self.assertRaises(ValueError):
                    intake.complete_epoch_annual_volumes(series, 2011, 2013)

    def test_zero_epoch_not_missing(self):
        self.assertEqual(intake.complete_epoch_annual_volumes(self.s * 0, 2011, 2013).sum(), 0)

    def test_duplicate_and_infinity_rejected(self):
        for series in (pd.concat([self.s, self.s.iloc[:1]]).sort_index(), self.s * np.inf):
            with self.subTest(size=len(series)):
                with self.assertRaises(ValueError):
                    intake.complete_epoch_annual_volumes(series, 2011, 2013)


class PublicationGuardTests(unittest.TestCase):
    def test_current_full_budget_is_not_available(self):
        status = verify_methodology.current_evidence()
        self.assertEqual(status["full_attribution_release"], "blocked")
        self.assertEqual(status["full_inflow_unavailable_months"], 396)
        self.assertEqual(status["missing_months_by_named_inflow"]["inflow_sefirdroor_km3_best"], 396)
        self.assertEqual(status["missing_calendar_rows"], [])
        self.assertEqual(len(status["blockers"]), 8)

    def test_default_rebuild_stops_before_any_builder(self):
        with patch.object(reproduce_prepared_inputs.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "before writing any result"):
                reproduce_prepared_inputs.main()
            run.assert_not_called()

    def test_finite_eight_basin_series_would_not_validate_physical_budget(self):
        # The guard is evidence-reviewed; filling a column must not certify it.
        with patch.object(verify_methodology, "current_evidence",
                          return_value={"full_attribution_release": "blocked",
                                        "blockers": [{"id": "river_boundary_support"}]}):
            with self.assertRaisesRegex(RuntimeError, "river_boundary_support"):
                verify_methodology.require_full_attribution()


if __name__ == "__main__":
    unittest.main()

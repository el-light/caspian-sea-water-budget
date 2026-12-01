"""Regression tests for the isolated, versioned ERA5-Land input repair."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from shapely.geometry import box
import xarray as xr

from docs.era5_land_correction.rebuild_20261025 import (
    ROOT, OUT, START, END, INFLOWS, affected, annual, epoch,
    monthly_axis, basin_means, sha, verify_frozen, apply_correction,
)


class CorrectionUnitTests(unittest.TestCase):
    def test_window_includes_only_eighteen_months(self):
        t=pd.date_range("2022-01-01","2024-12-01",freq="MS")
        self.assertEqual(affected(t).sum(),18)
        np.testing.assert_array_equal(t[affected(t)],pd.date_range(START,END,freq="MS"))

    def test_day_two_is_same_calendar_month(self):
        t=monthly_axis(pd.to_datetime(["2022-09-02","2024-02-02"]))
        np.testing.assert_array_equal(t,pd.to_datetime(["2022-09-01","2024-02-01"]))

    def test_duplicate_months_rejected(self):
        with self.assertRaises(ValueError):
            monthly_axis(pd.to_datetime(["2024-02-01","2024-02-02"]))

    def test_unsorted_months_rejected(self):
        with self.assertRaises(ValueError):
            monthly_axis(pd.to_datetime(["2024-03-02","2024-02-02"]))

    def test_leap_month_conversion_and_evaporation_sign(self):
        data={v:(("valid_time","latitude","longitude"),np.full((2,1,1),-1. if v=="e" else 1.))
              for v in ("tp","e","sro","ssro")}
        ds=xr.Dataset(data,coords={"valid_time":pd.to_datetime(["2023-02-02","2024-02-02"]),
                                  "latitude":[1.],"longitude":[1.]})
        geo=gpd.GeoDataFrame(geometry=[box(0,0,2,2)],crs=4326)
        with patch("docs.era5_land_correction.rebuild_20261025.gpd.read_file",return_value=geo):
            got,n=basin_means(ds,SimpleNamespace(path="unused",key="test"))
        self.assertEqual(n,1)
        np.testing.assert_allclose(got.p_test_cm,[2800.,2900.])
        np.testing.assert_allclose(got.e_test_cm,[-2800.,-2900.])
        np.testing.assert_allclose(got.surface_runoff_test_mm,[28000.,29000.])

    def test_partial_annual_total_unavailable(self):
        s=pd.Series(1.,index=pd.date_range("2024-01-01",periods=11,freq="MS"))
        self.assertTrue(np.isnan(annual(s).loc[2024]))

    def test_signed_annual_total_allowed(self):
        s=pd.Series(-1.,index=pd.date_range("2024-01-01",periods=12,freq="MS"))
        self.assertEqual(annual(s).loc[2024],-12.)

    def test_incomplete_epoch_not_shortened(self):
        self.assertTrue(np.isnan(epoch(pd.Series(1.,index=[2023]),2023,2024)))


@unittest.skipUnless((OUT / "input_correction_only/caspian_master_monthly_dataset.csv").exists(),
                     "Run the versioned correction before integration checks")
class CorrectionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=pd.read_csv(ROOT / "output/caspian_master_monthly_dataset.csv",index_col=0,parse_dates=True)
        cls.new=pd.read_csv(OUT / "input_correction_only/caspian_master_monthly_dataset.csv",index_col=0,parse_dates=True,float_precision="round_trip")
        cls.audit=json.loads((OUT / "audit.json").read_text())

    def test_frozen_files_and_script_still_match(self):
        verify_frozen()
        script=ROOT / "docs/era5_land_correction/rebuild_20261025.py"
        self.assertEqual(sha(script),self.audit["script_sha256"])

    def test_all_exported_csv_hashes_match(self):
        for path,digest in self.audit["output_sha256"].items():
            self.assertEqual(sha(OUT / path),digest,path)

    def test_every_value_outside_window_unchanged(self):
        mask=~affected(self.old.index)
        pd.testing.assert_frame_equal(self.old.loc[mask],self.new.loc[mask],check_exact=True)

    def test_unrelated_columns_and_missingness_unchanged(self):
        same=[c for c in self.old if c not in self.audit["changed_master_columns"]]
        pd.testing.assert_frame_equal(self.old[same],self.new[same],check_exact=True)
        pd.testing.assert_frame_equal(self.old.isna(),self.new.isna())

    def test_controls_and_all_ten_basin_extractions(self):
        controls=pd.read_csv(OUT / "grid_control_audit.csv")
        self.assertEqual(len(controls),8)
        self.assertTrue(controls.control_grid_values_identical.all())
        self.assertTrue(controls.control_max_absolute_difference_m.eq(0).all())
        self.assertTrue(controls.control_months.eq(18).all())
        b=pd.read_csv(OUT / "basin_extraction_audit.csv")
        self.assertEqual(b.basin.nunique(),10)
        self.assertEqual(len(b),40)
        self.assertTrue(b.old_extraction_vs_master_max_abs_native_units.le(5.01e-7).all())

    def test_frozen_coefficients_reproduce_new_predictions(self):
        calibration=pd.read_csv(ROOT / "output/methodology/calibration_metrics_full.csv")
        sources=pd.read_csv(ROOT / "output/caspian_runoff_proxy_calibration.csv").set_index("basin")
        mask=affected(self.new.index)
        for row in calibration.itertuples():
            x=self.new.loc[mask,sources.loc[row.basin,"proxy_col"]]
            expected=np.maximum(0,row.intercept+row.slope*x)
            np.testing.assert_allclose(self.new.loc[mask,f"inflow_{row.basin}_km3_calibrated_proxy"],expected,rtol=0,atol=1e-12)

    def test_missing_replacement_rejected(self):
        dates=pd.date_range(START,END,freq="MS")
        with self.assertRaisesRegex(ValueError,"Incomplete replacement"):
            apply_correction(self.old,pd.DataFrame(index=dates[:-1]),None,{})
        with self.assertRaisesRegex(ValueError,"Missing corrected"):
            apply_correction(self.old,pd.DataFrame({"p_volga_cm":np.nan},index=dates),None,{})

    def test_mass_balance_and_residual_change_sign(self):
        cols=[f"inflow_{b}_km3_best" for b in INFLOWS]
        # The preserved legacy master has partial 2026 totals outside the
        # manuscript window. They must be disclosed, not silently called complete.
        complete=self.new[cols].notna().all(axis=1)
        np.testing.assert_allclose(self.new.loc[complete,cols].sum(axis=1),self.new.loc[complete,"estimated_river_inflow_km3"],atol=4.1e-6,rtol=0,equal_nan=True)
        np.testing.assert_allclose(self.new.caspian_storage_change_km3-self.new.pe_sea_km3-self.new.estimated_river_inflow_km3,
                                   self.new.water_balance_residual_km3,atol=2e-6,rtol=0,equal_nan=True)
        dr=self.new.water_balance_residual_km3-self.old.water_balance_residual_km3
        dq=self.new.estimated_river_inflow_km3-self.old.estimated_river_inflow_km3
        # Storage is unavailable in the early archive, so compare the change
        # identity on the affected months, where both residuals are observed.
        mask=affected(self.new.index)
        self.assertTrue(dr.loc[mask].notna().all())
        np.testing.assert_allclose(dr.loc[mask],-dq.loc[mask],atol=2e-6,rtol=0)

    def test_preserved_partial_totals_are_flagged_and_outside_study(self):
        rows=pd.read_csv(OUT / "incomplete_legacy_total_months.csv",index_col=0,parse_dates=True)
        self.assertTrue((rows.index.year>2025).all())
        cols=[f"inflow_{b}_km3_best" for b in INFLOWS]
        expected=self.new.index[self.new[cols].isna().any(axis=1)&self.new.estimated_river_inflow_km3.notna()]
        pd.testing.assert_index_equal(rows.index,expected)

    def test_validation_independently_recomputed(self):
        a=pd.read_csv(OUT / "volga_annual_1993_2025.csv",index_col=0).loc[2011:2024]
        m=pd.read_csv(OUT / "volga_validation_metrics.csv").query("version=='corrected' and comparison=='professor_composite'").iloc[0]
        error=a.reconstruction_km3-a.published_composite_km3
        self.assertEqual(m.n,14)
        self.assertAlmostEqual(m.pearson_r,stats.pearsonr(a.reconstruction_km3,a.published_composite_km3).statistic,12)
        self.assertAlmostEqual(m.rmse_km3_year,np.sqrt(np.mean(error**2)),12)
        self.assertAlmostEqual(m.bias_reconstruction_minus_reference_km3_year,error.mean(),12)

    def test_table1_values_from_monthly_totals(self):
        t=pd.read_csv(OUT / "input_correction_only/table1_period_budget.csv").set_index("period")
        for period in t.index:
            a,b=period.split("-");sub=self.new.loc[a:b]
            self.assertAlmostEqual(t.loc[period,"river_inflow_km3_year"],sub.estimated_river_inflow_km3.sum()/(int(b)-int(a)+1),10)
            self.assertAlmostEqual(t.loc[period,"residual_km3_year"],sub.water_balance_residual_km3.sum()/(int(b)-int(a)+1),10)

    def test_table2_variance_change_is_raw_basins_only(self):
        old=pd.read_csv(ROOT / "output/methodology/component_uncertainty_propagation.csv").set_index("period")
        new=pd.read_csv(OUT / "input_correction_only/table2_legacy_uncertainty_envelope.csv").set_index("period")
        for period in new.index:
            a,b=period.split("-");years=int(b)-int(a)+1
            change=0.
            for basin in ("atrek","emba"):
                col=f"inflow_{basin}_km3_best"
                before=self.old.loc[a:b,col].sum()/years;after=self.new.loc[a:b,col].sum()/years
                change+=(.5*after)**2-(.5*before)**2
            self.assertAlmostEqual(new.loc[period,"sigma_river_km3_year"]**2-old.loc[period,"sigma_river_km3_year"]**2,change,9)

    def test_uncertainty_and_target_limits_not_removed(self):
        t=pd.read_csv(OUT / "input_correction_only/table2_legacy_uncertainty_envelope.csv")
        self.assertTrue(t.status.str.contains("not_confidence_interval").all())
        readiness=pd.read_csv(OUT / "publication_readiness.csv")
        self.assertTrue(readiness.status.eq("unverified_complete_mouth_budget").all())
        annual_values=pd.read_csv(OUT / "volga_annual_1993_2025.csv",index_col=0)
        self.assertEqual(annual_values.loc[2025,"yearbook_preliminary_edition_watermark"],True)
        self.assertEqual(annual_values.loc[2021,"yearbook_source_conflict"],True)
        self.assertIn("gauge_unspecified",annual_values.loc[2024,"composite_source_caveat"])


if __name__ == "__main__":
    unittest.main()

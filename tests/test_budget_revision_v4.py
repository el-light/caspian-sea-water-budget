"""Independent v4 audit: native inputs, matched periods and coherent ranges."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/budget_revision_20261104_v4'
DELTA = '2018-2024 minus 1993-2002'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


@unittest.skipUnless((OUT / 'audit.json').exists(), 'v4 not generated yet')
class BudgetV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads((OUT / 'audit.json').read_text())
        cls.scenarios = pd.read_csv(OUT / 'coherent_budget_scenarios.csv')
        cls.table2 = pd.read_csv(OUT / 'table2_uncertainty_components.csv').set_index('component')
        cls.monthly = pd.read_csv(OUT / 'budget_monthly.csv', index_col=0, parse_dates=True)

    def test_manifests(self):
        for name, expected in self.meta['input_sha256'].items():
            self.assertEqual(digest(ROOT / name), expected, name)
        for name, expected in self.meta['output_sha256'].items():
            self.assertEqual(digest(OUT / name), expected, name)

    def test_completed_target_and_extension_from_native_source(self):
        # Do not use any rebuild.py helper for this reconciliation.
        import xarray as xr
        m = pd.read_csv(ROOT / 'output/era5_land_correction_20261025/input_correction_only/caspian_master_monthly_dataset.csv', index_col=0, parse_dates=True)
        with xr.open_dataset(ROOT / 'data/discharge/grdc_caspian_rivers_monthly/grdc_large_region_monthly.nc') as ds:
            values = {}
            for key, sid in [('a', 2421400), ('b', 2421450), ('k', 2319200)]:
                s = ds.sel(id=sid).runoff_mean.to_series().replace(-999., np.nan)
                s.index = s.index.to_period('M').to_timestamp()
                native_volume = s * s.index.days_in_month * 86400 / 1e9
                # Prepared station volumes are explicitly serialized to 6
                # decimals. Reproduce that input precision before fitting;
                # the tributary multiplier otherwise amplifies rounding.
                values[key] = native_volume.round(6)
        paired = pd.concat([values['a'], values['b']], axis=1).dropna()
        ratio = paired.iloc[:, 1].sum() / paired.iloc[:, 0].sum()
        a, b = values['a'].reindex(m.index), values['b'].reindex(m.index)
        target = a.fillna(b / ratio) + b.fillna(a * ratio)

        def predict(x, y):
            pairs = pd.concat([x.rename('x'), y.rename('y')], axis=1).dropna()
            slope, offset = np.linalg.lstsq(np.c_[pairs.x, np.ones(len(pairs))], pairs.y, rcond=None)[0]
            return (x * slope + offset).clip(lower=0)

        pred = predict(m.runoff_sefirdroor_km3_proxy, target)
        factor = target.loc['2011':'2015'].sum() / pred.loc['2011':'2015'].sum()
        sefid = target.fillna(pred * factor)
        ural = predict(m.runoff_ural_with_region_km3_proxy, values['k'])
        other = m[[f'inflow_{k}_km3_best' for k in ('kura_aras', 'terek', 'sulak', 'atrek', 'emba')]].sum(axis=1, min_count=5)
        np.testing.assert_allclose((sefid + ural + other).reindex(self.monthly.index), self.monthly.nonvolga_km3_month, atol=1e-7, rtol=0)
        params = pd.read_csv(OUT / 'sefidrud_extension_parameters.csv').set_index('variant')
        self.assertAlmostEqual(params.loc['pooled_47_months', 'adjustment_factor'], factor, 7)
        self.assertEqual(params.loc['pooled_47_months', 'adjustment_months'], 60)
        self.assertEqual(target.last_valid_index(), pd.Timestamp('2016-09-01'))

    def test_level_not_used_as_change_allowance(self):
        obs = pd.read_csv(ROOT / 'data/validation/external_observations/caspian_small_rivers_external.csv')
        values = obs.loc[obs.river.eq('Terek') & obs.value_type.eq('observed'), 'value_km3_year']
        evidence = self.meta['outlet_stress']
        self.assertAlmostEqual(evidence['terek_mean_km3_year'], values.mean(), 10)
        expected = evidence['reference_gap_km3_year'] * (values.max()-values.min()) / values.mean()
        q = self.table2.loc['Outlet variability allowance on change']
        self.assertAlmostEqual(q.range_high_km3_year, expected, 8)
        self.assertAlmostEqual(q.range_low_km3_year, -expected, 8)
        self.assertLess(expected, 4.)
        self.assertFalse(any('delivery stress' in str(x) for x in self.table2.index))

    def test_coupled_pe_range_and_area_effect(self):
        area = pd.read_csv(OUT / 'pe_area_sensitivity.csv')
        for period in area.period.unique():
            subset = area.loc[area.period.eq(period)]
            base = subset.loc[subset.storage_case.eq('primary')].set_index('product').sea_pe_km3_year
            np.testing.assert_allclose(subset.sea_pe_km3_year - subset['product'].map(base), subset.area_effect_km3_year, atol=1e-7)
        delta = area.loc[area.period.eq(DELTA) & area['product'].ne('ncep')]
        q = self.table2.loc['Sea P-E including area sensitivities']
        self.assertAlmostEqual(q.range_low_km3_year, delta.sea_pe_km3_year.min(), 6)
        self.assertAlmostEqual(q.range_high_km3_year, delta.sea_pe_km3_year.max(), 6)

    def test_residual_extreme_witnesses_reconcile(self):
        witnesses = pd.read_csv(OUT / 'residual_range_witnesses.csv')
        np.testing.assert_allclose(witnesses.storage - witnesses.sea_pe - witnesses.volga - witnesses.nonvolga, witnesses.residual, atol=2e-7)
        for period in witnesses.period.unique():
            s = self.scenarios.loc[self.scenarios.period.eq(period)]
            w = witnesses.loc[witnesses.period.eq(period) & witnesses['range'].eq('selected')].set_index('endpoint')
            self.assertAlmostEqual(w.loc['minimum', 'residual'], s.residual.min(), 7)
            self.assertAlmostEqual(w.loc['maximum', 'residual'], s.residual.max(), 7)

    def test_scenarios_are_coherent_and_complete(self):
        s = self.scenarios
        keys = ['storage_case', 'pe_case', 'volga_case', 'nonvolga_case']
        self.assertEqual(len(s.drop_duplicates(keys)), 3024)
        for component in ['storage', 'sea_pe', 'volga', 'nonvolga', 'river', 'residual']:
            p = s.pivot(index=keys, columns='period', values=component)
            np.testing.assert_allclose(p[DELTA], p['2018-2024']-p['1993-2002'], atol=2e-7, rtol=0)
        np.testing.assert_allclose(s.storage-s.sea_pe-s.river, s.residual, atol=2e-7)

    def test_table1_reconciles_to_monthly_and_annual(self):
        table = pd.read_csv(OUT / 'table1_period_budget.csv', index_col=0)
        annual = pd.read_csv(OUT / 'budget_annual.csv', index_col=0)
        for col in table.columns:
            y = self.monthly[col+'_km3_month'].groupby(self.monthly.index.year).sum()
            np.testing.assert_allclose(y, annual[col+'_km3_year'], atol=2e-7, rtol=0)
            for period in table.index:
                first, last = map(int, period.split('-'))
                self.assertAlmostEqual(y.loc[first:last].mean(), table.loc[period, col], 6)

    def test_supplement_uses_matching_sefidrud_and_separate_allowance(self):
        sf = pd.read_csv(OUT / 'sefidrud_alternative_periods.csv', index_col=0)
        supplement = pd.read_csv(OUT / 'supplementary_structural_sensitivities.csv')
        for period in supplement.period.unique():
            cases = self.scenarios.loc[self.scenarios.period.eq(period)]
            keys = cases.nonvolga_case.str.split('__sefid_', n=1).str[1]
            if period == DELTA:
                low = cases.residual - 15 - keys.map(sf.loc['1993-2002'])
                high = cases.residual + 15 + keys.map(sf.loc['2018-2024'])
            else:
                low = cases.residual - 15
                high = cases.residual + keys.map(sf.loc[period])
            q = supplement.loc[supplement.period.eq(period) & supplement['case'].eq('legacy_whole_level_plus_zero_full_delivery')].iloc[0]
            self.assertAlmostEqual(low.min(), q.range_low_km3_year, 6)
            self.assertAlmostEqual(high.max(), q.range_high_km3_year, 6)

    def test_old_outputs_and_raw_gauge_fields_not_written(self):
        self.assertEqual(self.monthly.shape, (384, 6))
        for path in OUT.glob('*.csv'):
            self.assertFalse(any('grdc_' in str(c).lower() for c in pd.read_csv(path, nrows=0).columns), path.name)
        self.assertTrue(all(json.loads((OUT / 'checks.json').read_text()).values()))


if __name__ == '__main__':
    unittest.main()

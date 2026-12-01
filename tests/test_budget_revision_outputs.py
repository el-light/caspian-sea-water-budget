"""Independent reconciliation of the saved November revision, without writes."""
import hashlib
import json
from pathlib import Path
import unittest
import zipfile

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"output/budget_revision_20261103_v3"
PERIODS={"1993-2002":(1993,2002),"2003-2010":(2003,2010),"2011-2017":(2011,2017),"2018-2024":(2018,2024)}
DELTA="2018-2024 minus 1993-2002"


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()


@unittest.skipUnless((OUT/"audit.json").exists(),"Versioned outputs not built yet")
class SavedBudgetRevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.monthly=pd.read_csv(OUT/"budget_monthly.csv",index_col=0,parse_dates=True)
        cls.annual=pd.read_csv(OUT/"budget_annual.csv",index_col=0)
        cls.periods=pd.read_csv(OUT/"table1_period_budget.csv",index_col=0)
        cls.scenarios=pd.read_csv(OUT/"coherent_budget_scenarios.csv")
        cls.audit=json.loads((OUT/"audit.json").read_text())

    def test_input_and_output_manifests(self):
        for name,h in self.audit['input_sha256'].items():
            # v3 is immutable history: its runner/protocol are archived, while
            # the working copies intentionally evolve for subsequent versions.
            archived = OUT/'reproducibility'/Path(name).name
            path = archived if name in ('docs/budget_revision/rebuild.py', 'docs/budget_revision/PROTOCOL.md', 'docs/budget_revision/README.md') else ROOT/name
            self.assertEqual(digest(path),h,name)
        for name,h in self.audit['output_sha256'].items():
            self.assertEqual(digest(OUT/name),h,name)

    def test_serialized_balance(self):
        m=self.monthly
        np.testing.assert_allclose(m.storage_km3_month-m.sea_pe_km3_month-m.river_km3_month,m.residual_km3_month,atol=5e-8,rtol=0)
        np.testing.assert_allclose(m.volga_km3_month+m.nonvolga_km3_month,m.river_km3_month,atol=5e-8,rtol=0)

    def test_aggregate_without_runner_helpers(self):
        for component in ('storage','sea_pe','volga','nonvolga','river','residual'):
            direct=self.monthly[component+'_km3_month'].groupby(self.monthly.index.year).sum()
            np.testing.assert_allclose(direct,self.annual[component+'_km3_year'],atol=1e-7,rtol=0)
            for label,(a,b) in PERIODS.items():
                self.assertAlmostEqual(direct.loc[a:b].mean(),self.periods.loc[label,component],6)

    def test_professor_source_to_saved_monthly(self):
        with zipfile.ZipFile(ROOT/'prof_sent/ALL_DIGITIZED_CASPIAN_VOLGA_SERIES_CSV_PACKAGE.zip') as z:
            l=pd.read_csv(z.open('Master_Annual_Long.csv'))
        wide=l.pivot(index='Year',columns='Series_ID',values='Value')
        expected=np.r_[wide.loc[1993:2021,'VOLGA_Q_HR'],wide.loc[2022:2024,'GKS25_Q']]
        np.testing.assert_allclose(self.annual.volga_km3_year,expected,atol=1e-7,rtol=0)
        self.assertEqual(self.monthly.shape,(384,6))

    def test_scenario_balance_and_within_scenario_contrasts(self):
        s=self.scenarios
        np.testing.assert_allclose(s.storage-s.sea_pe-s.volga-s.nonvolga,s.residual,atol=2e-7,rtol=0)
        keys=['storage_case','pe_case','volga_case','nonvolga_case']
        for component in ['storage','sea_pe','volga','nonvolga','river','residual']:
            p=s.pivot(index=keys,columns='period',values=component)
            np.testing.assert_allclose(p[DELTA],p['2018-2024']-p['1993-2002'],atol=2e-7,rtol=0)
        self.assertEqual(len(s.drop_duplicates(keys)),1008)

    def test_uncertainty_range_is_scenario_range_not_difference_of_extrema(self):
        u=pd.read_csv(OUT/'uncertainty_by_period.csv')
        for period in [*PERIODS,DELTA]:
            q=u.loc[(u.period==period)&(u.component=='Residual selected scenarios')].iloc[0]
            residual=self.scenarios.loc[self.scenarios.period==period,'residual']
            self.assertAlmostEqual(q.range_low_km3_year,residual.min(),6)
            self.assertAlmostEqual(q.range_high_km3_year,residual.max(),6)
            self.assertTrue(pd.isna(q.conditional_standard_deviation_km3_year))

    def test_ncep_is_present_and_opposite(self):
        p=pd.read_csv(OUT/'pe_product_comparison.csv')
        p=p.loc[p.period==DELTA].set_index('product')
        self.assertEqual(len(p),5)
        self.assertGreater(p.loc['ncep','sea_pe_km3_year'],0)
        self.assertAlmostEqual(p.loc['era5','sea_pe_km3_year'],-42.08381698,5)

    def test_primary_is_within_pointwise_envelope(self):
        e=pd.read_csv(OUT/'annual_residual_selected_scenario_envelope.csv',index_col=0)
        r=self.annual.residual_km3_year
        self.assertTrue((r>=e.selected_scenario_low-1e-7).all())
        self.assertTrue((r<=e.selected_scenario_high+1e-7).all())

    def test_native_ural_and_sefidrud_recalculation(self):
        # Independent least squares, not the runner's fitting helper.
        import xarray as xr
        m=pd.read_csv(ROOT/'output/era5_land_correction_20261025/input_correction_only/caspian_master_monthly_dataset.csv',index_col=0,parse_dates=True)
        with xr.open_dataset(ROOT/'data/discharge/grdc_caspian_rivers_monthly/grdc_large_region_monthly.nc') as ds:
            values={}
            for name,sid in [('k',2319200),('a',2421400),('b',2421450)]:
                x=ds.sel(id=sid).runoff_mean.to_series().replace(-999.,np.nan)
                x.index=x.index.to_period('M').to_timestamp()
                values[name]=x*x.index.days_in_month*86400/1e9
        pairs=pd.concat([values['a'],values['b']],axis=1).dropna()
        ratio=pairs.iloc[:,1].sum()/pairs.iloc[:,0].sum()
        self.assertAlmostEqual(ratio,self.audit['repairs']['sefidrud_ratio_pooled'],5)
        a,b=values['a'].reindex(m.index),values['b'].reindex(m.index)
        target=a+b.fillna(a*ratio)
        saved=pd.read_csv(OUT/'nonvolga_model_coefficients.csv').set_index('model')
        for name,predictor,y in [('ural_kushum_only','runoff_ural_with_region_km3_proxy',values['k']),
                                 ('sefidrud_pooled_47_months','runoff_sefirdroor_km3_proxy',target)]:
            paired=pd.concat([m[predictor].rename('x'),y.rename('y')],axis=1).dropna()
            slope,intercept=np.linalg.lstsq(np.c_[paired.x,np.ones(len(paired))],paired.y,rcond=None)[0]
            self.assertAlmostEqual(saved.loc[name,'slope'],slope,5)
            self.assertAlmostEqual(saved.loc[name,'intercept'],intercept,5)

    def test_no_raw_grdc_fields_exported(self):
        for path in OUT.glob('*.csv'):
            columns=pd.read_csv(path,nrows=0).columns
            self.assertFalse(any('grdc' in c.lower() or 'kushum_m3s' in c.lower() for c in columns),path.name)

    def test_stress_extrema_keep_matching_sefidrud_model(self):
        u=pd.read_csv(OUT/'uncertainty_by_period.csv')
        coeff=pd.read_csv(OUT/'nonvolga_model_coefficients.csv').set_index('model')
        m=pd.read_csv(ROOT/'output/era5_land_correction_20261025/input_correction_only/caspian_master_monthly_dataset.csv',index_col=0,parse_dates=True)
        means={}
        for name,row in coeff.loc[coeff.index.str.startswith('sefidrud_')].iterrows():
            prediction=(m.runoff_sefirdroor_km3_proxy*row.slope+row.intercept).clip(lower=0)
            means[name.removeprefix('sefidrud_')]={p:prediction.loc[str(a):str(b)].sum()/(b-a+1) for p,(a,b) in PERIODS.items()}
        allowance=self.audit['outlet_stress']['rounded_outlet_stress_km3_year']
        for period in [*PERIODS,DELTA]:
            s=self.scenarios.loc[self.scenarios.period==period]
            low,high=[],[]
            for row in s.itertuples():
                f=means[row.nonvolga_case.split('__sefid_')[1]]
                if period==DELTA:
                    low.append(row.residual-allowance-f['1993-2002'])
                    high.append(row.residual+allowance+f['2018-2024'])
                else:
                    low.append(row.residual-allowance)
                    high.append(row.residual+f[period])
            q=u.loc[(u.period==period)&(u.component=='Residual with outlet/delivery stresses')].iloc[0]
            self.assertAlmostEqual(min(low),q.range_low_km3_year,6)
            self.assertAlmostEqual(max(high),q.range_high_km3_year,6)


if __name__=='__main__': unittest.main()

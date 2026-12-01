"""Independent small-sample checks for the v6 manuscript supplement."""
import itertools
import unittest

import numpy as np
from scipy import stats
import statsmodels.api as sm

from docs.budget_revision.secondary_statistics import trend, segment_costs, piecewise, pettitt


class SecondaryStatisticsTests(unittest.TestCase):
    def test_hac_matches_statsmodels_all_conventions(self):
        rng = np.random.default_rng(72)
        x = np.arange(40.) / 12
        y = .2*x + rng.normal(size=40)
        for correction, use_t, lag in itertools.product((True, False), (True, False), (1, 12)):
            got = trend(x, y, lag=lag, correction=correction, use_t=use_t)
            expected = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC",
                cov_kwds={"maxlags": lag, "use_correction": correction}, use_t=use_t)
            np.testing.assert_allclose([got["slope"], got["hac_se"]],
                                       [expected.params[1], expected.bse[1]], atol=1e-12)
            np.testing.assert_allclose([got["hac_ci95_low"], got["hac_ci95_high"]],
                                       expected.conf_int()[1], atol=1e-12)

    def test_hac_gap_does_not_join_adjacent_observations(self):
        calendar = np.array([0, 1, 2, 5, 6, 7, 8])
        x = calendar / 12
        y = np.array([1, 3, 0, 4, 2, 8, 4.])
        design = np.column_stack([np.ones(len(x)), x])
        fit = sm.OLS(y, design).fit()
        score = design * fit.resid[:, None]
        kernel = np.maximum(0, 1-abs(calendar[:, None]-calendar[None, :])/3)
        bread = np.linalg.inv(design.T @ design)
        covariance = bread @ score.T @ kernel @ score @ bread
        got = trend(x, y, lag=2, correction=False, calendar=calendar)
        np.testing.assert_allclose(got["hac_se"], np.sqrt(covariance[1, 1]), atol=1e-12)
        self.assertNotAlmostEqual(got["hac_se"], trend(x, y, lag=2, correction=False)["hac_se"])

    def test_segment_costs_against_explicit_lstsq(self):
        rng = np.random.default_rng(1963)
        y = rng.normal(size=25) + np.arange(25)*.6
        cost = segment_costs(y, 3)
        for start in range(23):
            for end in range(start+3, 26):
                x = sm.add_constant(np.arange(start, end))
                residual = y[start:end] - x @ np.linalg.lstsq(x, y[start:end], rcond=None)[0]
                self.assertAlmostEqual(cost[start, end], residual @ residual, places=9)

    def test_dynamic_programming_against_exhaustive_partitions(self):
        y = np.array([0, 2, 3, 2, 5, 6, 3, 2, 6, 7, 2, 0, 3, 6.])
        cost = segment_costs(y, 3)
        for row in piecewise(y, minimum=3, max_breaks=3):
            possible = []
            for breaks in itertools.combinations(range(3, len(y)-2), row["break_count"]):
                edges = (0,) + breaks + (len(y),)
                if min(np.diff(edges)) >= 3:
                    possible.append(sum(cost[a, c] for a, c in zip(edges[:-1], edges[1:])))
            self.assertAlmostEqual(row["rss"], min(possible), places=9)
            self.assertEqual(row["parameters"], 2*(row["break_count"]+1)+row["break_count"])
        self.assertEqual(sum(r["selected"] for r in piecewise(y, 3)), 1)

    def test_pettitt_rank_formula_against_pairwise_signs_with_ties(self):
        y = np.array([1, 1, 3, 2, 5, 7, 5, 8.])
        pairwise = [np.sign(y[:t, None]-y[None, t:]).sum() for t in range(1, len(y))]
        got = pettitt(y, block=2, permutations=99)
        self.assertEqual(got["statistic"], max(abs(np.array(pairwise))))
        self.assertEqual(got["split_index"], int(np.argmax(abs(np.array(pairwise))))+1)

    def test_pettitt_seed_and_probability(self):
        y = np.arange(25.)
        first = pettitt(y, block=3, permutations=99, seed=4)
        self.assertEqual(first, pettitt(y, block=3, permutations=99, seed=4))
        self.assertGreaterEqual(first["p_block"], .01)
        self.assertLessEqual(first["p_block"], 1.)

    def test_pettitt_constant_series(self):
        got = pettitt(np.ones(12), block=3, permutations=99)
        self.assertEqual(got["statistic"], 0)
        self.assertEqual(got["p_block"], 1)
        self.assertEqual(got["p_iid_approx"], 1)

    def test_incomplete_inputs_fail(self):
        with self.assertRaises(ValueError):
            piecewise([1., np.nan, 3, 4], 3)
        with self.assertRaises(ValueError):
            piecewise([1., 2], 3)
        with self.assertRaises(ValueError):
            trend([0, 1, 2], [0, 1, 2])
        with self.assertRaises(ValueError):
            pettitt([0, 1, np.nan, 4])


if __name__ == "__main__":
    unittest.main()

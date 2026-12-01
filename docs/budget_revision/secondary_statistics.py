"""Pure statistical helpers for the v6 manuscript supplement."""
from __future__ import annotations

import numpy as np
from scipy import stats


def trend(x, y, lag=1, correction=True, use_t=True, calendar=None):
    """OLS and calendar-aware Bartlett Newey–West covariance, no gap joining."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    calendar = np.arange(len(y)) if calendar is None else np.asarray(calendar)
    if (len(x) != len(y) or len(y) < 4 or not np.isfinite(x).all()
            or not np.isfinite(y).all() or np.any(np.diff(x) <= 0)
            or len(np.unique(calendar)) != len(y)):
        raise ValueError("Invalid trend inputs")
    design = np.column_stack([np.ones(len(x)), x - x[0]])
    bread = np.linalg.inv(design.T @ design)
    beta = bread @ design.T @ y
    residual = y - design @ beta
    score = design * residual[:, None]
    meat = score.T @ score
    lookup = {int(t): i for i, t in enumerate(calendar)}
    for ell in range(1, lag + 1):
        pairs = [(i, lookup[int(t) - ell]) for i, t in enumerate(calendar)
                 if int(t) - ell in lookup]
        if pairs:
            i, j = np.asarray(pairs).T
            cross = score[i].T @ score[j]
            meat += (1 - ell / (lag + 1)) * (cross + cross.T)
    covariance = bread @ meat @ bread
    if correction:
        covariance *= len(y) / (len(y) - 2)
    hac_se = np.sqrt(max(0, covariance[1, 1]))
    ols_se = np.sqrt((residual @ residual) / (len(y) - 2) * bread[1, 1])
    crit = stats.t.ppf(.975, len(y) - 2) if use_t else stats.norm.ppf(.975)
    ols_crit = stats.t.ppf(.975, len(y) - 2)
    return {"slope": beta[1], "ols_se": ols_se,
            "ols_ci95_low": beta[1] - ols_crit * ols_se,
            "ols_ci95_high": beta[1] + ols_crit * ols_se,
            "hac_se": hac_se, "hac_ci95_low": beta[1] - crit * hac_se,
            "hac_ci95_high": beta[1] + crit * hac_se, "n": len(y)}


def segment_costs(y, minimum):
    """SSE of a line on every admissible [start,end), via centred sums."""
    y = np.asarray(y, float)
    if not np.isfinite(y).all() or minimum < 3:
        raise ValueError("Invalid piecewise-linear input")
    n = len(y)
    y = y - y.mean()
    t = np.arange(n, dtype=float)
    sums = [np.r_[0., np.cumsum(v)] for v in (y, y*y, t*y)]
    costs = np.full((n + 1, n + 1), np.inf)
    for a in range(n - minimum + 1):
        ends = np.arange(a + minimum, n + 1)
        length = ends - a
        sy, sy2, sty = (v[ends] - v[a] for v in sums)
        txmean = (a + ends - 1) / 2
        sxx = length * (length**2 - 1) / 12
        sxy = sty - txmean * sy
        costs[a, ends] = np.maximum(0., sy2 - sy**2 / length - sxy**2 / sxx)
    return costs


def piecewise(y, minimum, max_breaks=3):
    """Exact dynamic programming, with each break charged one BIC parameter."""
    y = np.asarray(y, float)
    n = len(y)
    costs = segment_costs(y, minimum)
    dp = np.full((max_breaks + 2, n + 1), np.inf)
    prev = np.full_like(dp, -1, dtype=int)
    dp[0, 0] = 0.
    results = []
    for segments in range(1, max_breaks + 2):
        for end in range(segments * minimum, n + 1):
            starts = np.arange((segments - 1)*minimum, end - minimum + 1)
            candidates = dp[segments - 1, starts] + costs[starts, end]
            chosen = int(np.argmin(candidates))
            dp[segments, end] = candidates[chosen]
            prev[segments, end] = starts[chosen]
        if not np.isfinite(dp[segments, n]):
            continue
        edges = []
        end = n
        for j in range(segments, 0, -1):
            start = prev[j, end]
            if start > 0:
                edges.append(int(start))
            end = start
        breaks = sorted(edges)
        rss = float(dp[segments, n])
        parameters = 2*segments + segments - 1
        bic = n*np.log(max(rss, 1e-12)/n) + parameters*np.log(n)
        results.append({"break_count": segments-1, "breaks": breaks,
                        "rss": rss, "bic": bic, "parameters": parameters})
    if not results:
        raise ValueError("Insufficient data for minimum segment length")
    chosen = min(results, key=lambda v: (v["bic"], v["break_count"]))["break_count"]
    for result in results:
        result["selected"] = result["break_count"] == chosen
    return results


def pettitt(y, block=3, permutations=3999, seed=20261105):
    """Single location shift; primary result is exploratory block permutation."""
    y = np.asarray(y, float)
    if len(y) < 4 or not np.isfinite(y).all() or not 1 <= block < len(y):
        raise ValueError("Invalid Pettitt inputs")
    n = len(y)
    ranks = stats.rankdata(y)
    u = 2*np.cumsum(ranks) - np.arange(1, n + 1)*(n + 1)
    split = int(np.argmax(abs(u[:-1]))) + 1
    statistic = float(abs(u[split - 1]))
    nominal = min(1., 2*np.exp(-6*statistic**2/(n**3+n**2)))
    blocks = [ranks[i:i+block] for i in range(0, n, block)]
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(permutations):
        rp = np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])
        up = 2*np.cumsum(rp) - np.arange(1, n + 1)*(n + 1)
        exceed += np.max(abs(up[:-1])) >= statistic
    return {"split_index": split, "statistic": statistic, "p_iid_approx": nominal,
            "p_block": (1+exceed)/(permutations+1), "block_length": block,
            "permutations": permutations, "seed": seed, "block_count": len(blocks)}

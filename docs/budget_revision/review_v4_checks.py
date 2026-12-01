"""Checks for Deep Review v4: Volga splice, Pettitt block alignment, ERA5 spatial weights.

Reads frozen inputs and the v7 output; changes nothing in v6 or v7.

Run with ds Python: python -B docs/budget_revision/review_v4_checks.py --out output/deep_review_v4_checks_20261108
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy import stats
import shapely
from shapely.geometry import box
from shapely.ops import transform
import xarray as xr

from docs.budget_revision import rebuild as b
from docs.budget_revision.secondary_statistics import pettitt

V7 = ROOT / "output/budget_revision_20261107_v7"
SEED = 20261105


def volga_splice():
    """Lahijani et al. (2023) and Ginzburg et al. (2025) over their common years."""
    with zipfile.ZipFile(ROOT / "prof_sent/ALL_DIGITIZED_CASPIAN_VOLGA_SERIES_CSV_PACKAGE.zip") as z:
        w = pd.read_csv(z.open("Master_Annual_Long.csv")).pivot(index="Year", columns="Series_ID", values="Value")
    a, g = w.VOLGA_Q_HR, w.GKS25_Q
    d = (g - a).dropna()
    composite = pd.read_csv(V7 / "volga_annual_sources.csv", index_col=0).composite
    assert np.allclose(composite, pd.concat([a.loc[1993:2021], g.loc[2022:2024]]))
    change = lambda s: s.loc[2018:2024].mean() - s.loc[1993:2002].mean()
    return {"first_year": int(d.index.min()), "last_year": int(d.index.max()), "years": len(d),
            "mean_difference": d.mean(), "sd_difference": d.std(), "max_abs_difference": d.abs().max(),
            "r": np.corrcoef(a.loc[d.index], g.loc[d.index])[0, 1],
            "mean_difference_1993_2002": d.loc[1993:2002].mean(), "mean_difference_2018_2021": d.loc[2018:2021].mean(),
            "change_composite": change(composite), "change_ginzburg_only": change(g)}


def pettitt_leading_remainder(y, block, permutations=3999, seed=SEED):
    """As secondary_statistics.pettitt, but the shorter block is the first one."""
    ranks = stats.rankdata(y)
    n = len(ranks)
    u = 2 * np.cumsum(ranks) - np.arange(1, n + 1) * (n + 1)
    statistic = np.abs(u[:-1]).max()
    edges = [0, *range(n % block or block, n, block), n]
    blocks = [ranks[i:j] for i, j in zip(edges[:-1], edges[1:])]
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(permutations):
        rp = np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])
        up = 2 * np.cumsum(rp) - np.arange(1, n + 1) * (n + 1)
        exceed += np.abs(up[:-1]).max() >= statistic
    return (1 + exceed) / (permutations + 1)


def block_alignment():
    budget = pd.read_csv(V7 / "budget_monthly.csv", index_col=0, parse_dates=True)
    rows = []
    for component in ("volga", "sea_pe", "nonvolga"):
        y = b.annual(budget[f"{component}_km3_month"]).to_numpy()
        rows.append({"component": component, "p_remainder_last": pettitt(y, block=3, seed=SEED)["p_block"],
                     "p_remainder_first": pettitt_leading_remainder(y, 3)})
    return pd.DataFrame(rows)


def era5_weights():
    """ERA5 P−E contrast with cell-centre cos-latitude weights (primary) and polygon-intersection areas."""
    era = xr.open_dataset(ROOT / "data/era5-caspian-sea/data_stream-moda_stepType-avgad.nc")
    poly = gpd.read_file(ROOT / "data/CaspianSea.gpkg").to_crs(4326).geometry.union_all()
    lat, lon = era.latitude.values, era.longitude.values
    lon2, lat2 = np.meshgrid(lon, lat)
    t = pd.to_datetime(era.valid_time.values)
    pe = (era.tp.values + era.e.values) * 100 * t.days_in_month.values[:, None, None]
    project = Transformer.from_crs(4326, 6933, always_xy=True).transform
    half = abs(lat[1] - lat[0]) / 2
    weights = {"cell_centre": shapely.contains_xy(poly, lon2, lat2) * np.cos(np.deg2rad(lat2)),
               "intersection_area": np.array([[transform(project, box(x - half, y - half, x + half, y + half).intersection(poly)).area
                                               for x in lon] for y in lat])}
    budget = pd.read_csv(V7 / "budget_monthly.csv", index_col=0, parse_dates=True)
    area = pd.read_csv(V7 / "sea_level_volume_through_202602.csv", index_col=0, parse_dates=True).caspian_area_km2.reindex(budget.index)
    out = {}
    for name, w in weights.items():
        w = np.where(np.isfinite(pe[0]), w, 0)
        rate = pd.Series((pe * w).sum((1, 2)) / w.sum(), index=t.to_period("M").to_timestamp()).reindex(budget.index)
        out[name] = b.period_values(rate * area * 1e-5)[b.DELTA]
    assert abs(out["cell_centre"] - b.period_values(budget.sea_pe_km3_month)[b.DELTA]) < 1e-5
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    if out.exists():
        raise FileExistsError(out)
    results = {"volga_splice": volga_splice(), "era5_pe_contrast_by_weights": era5_weights()}
    alignment = block_alignment()
    out.mkdir(parents=True)
    alignment.to_csv(out / "pettitt_block_alignment.csv", index=False)
    (out / "checks.json").write_text(json.dumps(results, indent=1, default=float))
    print(json.dumps(results, indent=1, default=float))
    print(alignment.to_string(index=False))


if __name__ == "__main__":
    main()

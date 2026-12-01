"""Generate SHA-256 hashes for every existing file consumed by the analysis.

The registry includes prepared core inputs, spatial sidecars, validation
products, and context inputs read by the pipeline. Generated outputs are not
hashed as inputs except for the two legacy prepared tables that the main builder
explicitly consumes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from caspian_pipeline_config import BASINS, PATHS, ROOT


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inputs() -> list[Path]:
    files: set[Path] = set()
    for path in PATHS.values():
        if path.exists() and path.is_file():
            files.add(path)
            if path.suffix.lower() == ".shp":
                files.update(p for p in path.parent.glob(path.stem + ".*") if p.is_file())
    for basin in BASINS:
        path = basin.path
        if path.exists():
            files.update(p for p in path.parent.glob(path.stem + ".*") if p.is_file())
    extras = [
        ROOT / "data/dahiti/dahiti.csv",
        ROOT / "data/altimetry_grealm/grealm_caspian_lake000270.10d.2.txt",
        ROOT / "data/hydroweb/C3S_LWL_SW-ASIA_CASPIAN_HYLA0000001_42.00N_050.00E_altimetry_5.0_19920927_20241229_R20250228.nc",
        ROOT / "data/GRCTellus.JPL.200204_202505.GLO.RL06.3M.MSCNv04CRI.nc",
        ROOT / "data/era5-caspian-sea/data_stream-moda_stepType-avgad.nc",
        ROOT / "data/ncep/prate.sfc.mon.mean.nc",
        ROOT / "data/ncep/lhtfl.sfc.mon.mean.nc",
        ROOT / "data/ncep/land.sfc.gauss.nc",
    ]
    files.update(p for p in extras if p.exists())
    return sorted(files, key=lambda p: str(p.relative_to(ROOT)))


def main() -> None:
    rows = [
        {"file": str(path.relative_to(ROOT)), "sha256": sha256(path), "bytes": path.stat().st_size}
        for path in inputs()
    ]
    out = ROOT / "output/input_data_hashes.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} hashes to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

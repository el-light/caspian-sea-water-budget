"""Download Caspian-region subsets of independent climate data used to check the water-budget terms.

NASA GES DISC (Earthdata Cloud OPeNDAP; needs an Earthdata login in ~/.netrc with the
"NASA GESDISC DATA ARCHIVE" application authorized):
  MERRA-2 (1980-2025) over-sea P and E, basin precipitation and land runoff; GLDAS Noah 2.0
  (1948-2014) land-model runoff; GPCP v3.3 (1983-2025) and IMERG v07 (1998-2025) satellite-gauge precipitation.
TerraClimate (1979-2025, no login): gauge-informed precipitation, evapotranspiration, runoff, snow and temperature.

Box 36-62 N, 32-62 E. Resumable: existing valid files are skipped.

Usage: python fetch_climate_validation_data.py [merra2_const merra2_flx merra2_lnd gldas20 gpcp imerg terraclimate]
"""
from __future__ import annotations

import csv
import hashlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
import xarray as xr

ROOT = Path(__file__).resolve().parent
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
TERRACLIMATE = "https://thredds.northwestknowledge.net/thredds/ncss/TERRACLIMATE_ALL/data/TerraClimate_{var}_{year}.nc"
DATASETS = {
    "merra2_const": dict(concept="C1276812819-GES_DISC", out="data/merra2", temporal=None,
                         variables=("FRLAKE", "FROCEAN", "FRLAND", "FRLANDICE"), lat=(252, 304), lon=(339, 388)),
    "merra2_flx": dict(concept="C1276812868-GES_DISC", out="data/merra2", temporal="1980-01-01T00:00:00Z,2025-12-31T23:59:59Z",
                       variables=("EVAP", "PRECTOTCORR", "PRECTOT"), lat=(252, 304), lon=(339, 388)),
    "merra2_lnd": dict(concept="C1276812856-GES_DISC", out="data/merra2", temporal="1980-01-01T00:00:00Z,2025-12-31T23:59:59Z",
                       variables=("RUNOFF", "BASEFLOW", "PRECTOTLAND", "EVLAND"), lat=(252, 304), lon=(339, 388)),
    "gldas20": dict(concept="C1233767569-GES_DISC", out="data/gldas-noah-2.0", temporal="1948-01-01T00:00:00Z,2014-12-31T23:59:59Z",
                    variables=("Qs_acc", "Qsb_acc", "Rainf_f_tavg", "Evap_tavg", "SWE_inst"), lat=(384, 487), lon=(848, 967)),
    "gpcp": dict(concept="C3405935516-GES_DISC", out="data/gpcp-v3.3", temporal="1983-01-01T00:00:00Z,2025-12-31T23:59:59Z",
                 variables=("sat_gauge_precip", "gauge_relative_weight"), lat=(56, 107), lon=(424, 483)),
    "imerg": dict(concept="C2723754851-GES_DISC", out="data/imerg-v07", temporal="1998-01-01T00:00:00Z,2025-12-31T23:59:59Z",
                  variables=("precipitation", "gaugeRelativeWeighting"), lat=(1260, 1519), lon=(2120, 2419), group="/Grid", lon_first=True),
    "terraclimate": dict(out="data/terraclimate", years=(1979, 2025), variables=("ppt", "aet", "pet", "q", "swe", "tmax")),
}
local = threading.local()


def session() -> requests.Session:
    if not hasattr(local, "s"):
        local.s = requests.Session()
    return local.s


def jobs(spec) -> list[tuple[str, str, tuple]]:
    if "concept" not in spec:
        return [(f"TerraClimate_{v}_{y}.nc", TERRACLIMATE.format(var=v, year=y), (v,))
                for v in spec["variables"] for y in range(spec["years"][0], spec["years"][1] + 1)]
    params = {"collection_concept_id": spec["concept"], "page_size": 2000, "sort_key": "start_date"}
    if spec["temporal"]:
        params["temporal"] = spec["temporal"]
    out = []
    for it in requests.get(CMR, params=params, timeout=120).json()["items"]:
        url = next(u["URL"] for u in it["umm"]["RelatedUrls"] if u.get("Subtype") == "OPENDAP DATA")
        out.append((it["umm"]["GranuleUR"].split(":", 1)[1], url, spec["variables"]))
    return out


def request(url, spec, variables):
    if "concept" not in spec:
        return url, {"var": variables[0], "north": 62, "south": 36, "west": 32, "east": 62, "horizStride": 6,
                     "temporal": "all", "accept": "netcdf"}
    g = spec.get("group", "")
    (a, b), (c, d) = spec["lat"], spec["lon"]
    lat, lon = f"[{a}:1:{b}]", f"[{c}:1:{d}]"
    space = lon + lat if spec.get("lon_first") else lat + lon
    parts = [f"{g}/{v}[0:1:0]{space}" for v in variables] + [f"{g}/lat{lat}", f"{g}/lon{lon}", f"{g}/time"]
    return url + ".dap.nc4", {"dap4.ce": ";".join(parts)}


def valid(path: Path, spec, variables) -> bool:
    try:
        with xr.open_dataset(path, group=spec.get("group", "").strip("/") or None) as ds:
            return all(v in ds for v in variables) and ("concept" in spec or ds.sizes["time"] == 12)
    except Exception:
        return False


def fetch(name, url, variables, spec, out: Path) -> str:
    path = out / name
    if path.exists() and valid(path, spec, variables):
        return "skipped"
    for _ in range(3):
        target, params = request(url, spec, variables)
        r = session().get(target, params=params, timeout=300)
        if r.status_code in (401, 403):
            raise PermissionError(f"HTTP {r.status_code}: authorize 'NASA GESDISC DATA ARCHIVE' in your Earthdata profile")
        if r.ok:
            path.write_bytes(r.content)
            if valid(path, spec, variables):
                return "downloaded"
    path.unlink(missing_ok=True)
    return "failed"


def manifest(out: Path):
    rows = [{"file": p.name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(out.iterdir()) if p.suffix in (".nc", ".nc4", ".HDF5")]
    with open(out / "MANIFEST.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


def main(names):
    for key in names:
        spec = DATASETS[key]
        out = ROOT / spec["out"]
        out.mkdir(parents=True, exist_ok=True)
        todo = jobs(spec)
        print(f"{key}: {len(todo)} files -> {out.relative_to(ROOT)}", flush=True)
        print(f"  first: {fetch(*todo[0], spec, out)}", flush=True)
        counts = {"downloaded": 0, "skipped": 0, "failed": 0}
        with ThreadPoolExecutor(6 if "concept" in spec else 4) as pool:
            for i, f in enumerate(as_completed(pool.submit(fetch, *job, spec, out) for job in todo[1:]), 1):
                counts[f.result()] += 1
                if i % 100 == 0:
                    print(f"  {i}/{len(todo) - 1} {counts}", flush=True)
        print(f"  done {counts}", flush=True)
        manifest(out)


if __name__ == "__main__":
    main(sys.argv[1:] or list(DATASETS))

"""Archive explicitly identified public sources for the v6 Kura review."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/validation/kura_search_20261105"
SOURCES = {
    "imanov2023.pdf": "https://open.icm.edu.pl/bitstreams/630f23c1-d0d1-41d2-b524-59b25b9e62a3/download",
    "euwi_kura_delta2021.pdf": "https://euwipluseast.eu/images/2021/11/AZ_PI_Kura_delta_July21.pdf",
    "azerbaijan_nap2024.pdf": "https://unfccc.int/sites/default/files/resource/2024_NAP_Azerbaijan.pdf",
    "ostrovskaya2023.html": "https://sciencejournals.ru/view-article/?a=IzvGeo2306010Ostrovskaya&j=izvgeo&n=6&v=87&y=2023",
    "meteo_hydrology_index.html": "https://meteo.az/index.php?ln=az&pg=79",
    "meteo_monthly_review.html": "https://meteo.az/index.php?ln=az&pg=74",
    **{f"meteo_{month}.html": f"https://meteo.az/index.php?ln=az&pg={page}" for month, page in
       (("202407", 461), ("202408", 459), ("202409", 463), ("202410", 469),
        ("202411", 473), ("202412", 478))},
}


def fetch(item):
    name, url = item
    path = DATA / "sources" / name
    try:
        if path.exists():
            body = path.read_bytes()
        else:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=45) as response:
                body = response.read()
            if name.endswith(".pdf") and not body.startswith(b"%PDF"):
                raise ValueError("Not a PDF")
            path.write_bytes(body)
        result = {"filename": name, "url": url, "retrieval_date": "2026-11-05",
                  "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "status": "saved"}
    except Exception as error:
        result = {"filename": name, "url": url, "status": "failed", "error": str(error)}
    print(name, result["status"], flush=True)
    return result


if __name__ == "__main__":
    (DATA / "sources").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        manifest = list(pool.map(fetch, SOURCES.items()))
    (DATA / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

"""Publication map of the eight unchanged v6 runoff integration domains.

Run from any directory with --out NEW_DIRECTORY. Never overwrites earlier
figures, calculation results, source layers, or the manuscript.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from caspian_pipeline_config import BASINS, BALANCE_BASIN_KEYS, PATHS
from docs.budget_revision import rebuild as b
from docs.budget_revision.relabel_v6_figures import BASELINE, check_manifest

SOURCE = ROOT / "data/validation/study_area_map_20261107"
COORDINATE_PAPER = SOURCE / "kaznu_ecology_2019_60_3.pdf"
MAKHAMBET_LAT = 47 + 40 / 60 + 18.15 / 3600
MAKHAMBET_LON = 51 + 34 / 60 + 47.89 / 3600

# Stable display order; calculation order/geometries are not changed.
DOMAINS = (
    ("volga", "Volga", "#2878ad"),
    ("ural_with_region", "Ural + adjacent region*", "#00a0a6"),
    ("emba", "Emba region*", "#9467bd"),
    ("terek", "Terek", "#858000"),
    ("sulak", "Sulak / coastal region*", "#5e6c73"),
    ("kura_araks", "Kura-Aras", "#a25a3c"),
    ("sefirdroor", "Sefidrud", "#c051a1"),
    ("atrek", "Atrek region*", "#d4473c"),
)
STATIONS = (
    (1, 6977100, "Volga - Volgograd Power Plant", "grdc"),
    (2, 2319200, "Ural - Kushum", "kushum"),
    (3, 2919100, "Ural - Orenburg", "historical"),
    (4, None, "Ural - Makhambet", "comparison"),
    (5, 6984500, "Terek - Vladikavkaz", "grdc"),
    (6, 6984700, "Sulak - Guerguebil", "grdc"),
    (7, 6590700, "Kura-Aras - Surra", "grdc"),
    (8, 2421450, "Sefidrud - Gilvan", "grdc"),
    (9, 2421400, "Sefidrud - Looshan", "grdc"),
)
SYMBOLS = {
    "grdc": ("o", "#ce6a0a"),
    "kushum": ("s", "#1d5453"),
    "historical": ("^", "#ce6a0a"),
    "comparison": ("D", "#1d5453"),
}


def station_metadata():
    inventory = pd.read_csv(PATHS["grdc_inventory"]).set_index("id")
    if inventory.index.has_duplicates:
        raise ValueError("Duplicate GRDC inventory identities")
    rows = []
    for number, grdc_id, label, role in STATIONS:
        if grdc_id is None:
            lon, lat = MAKHAMBET_LON, MAKHAMBET_LAT
            source = "Salmurzauly et al. 2019, DOI 10.26577/EJE-2019-3-e3, p. 32"
        else:
            row = inventory.loc[grdc_id]
            lon, lat = float(row.lon), float(row.lat)
            source = str(PATHS["grdc_inventory"].relative_to(ROOT))
        rows.append({"map_number": number, "label": label, "role": role,
                     "grdc_id": str(grdc_id) if grdc_id else "",
                     "kazhydromet_id": "19072" if number == 2 else "19801" if number == 4 else "",
                     "longitude_deg_e": lon, "latitude_deg_n": lat,
                     "coordinate_source": source})
    result = pd.DataFrame(rows)
    if result.duplicated(["longitude_deg_e", "latitude_deg_n"]).any():
        raise ValueError("Duplicated station location")
    return result


def load_domains():
    specs = {s.key: s for s in BASINS}
    if set(key for key, _, _ in DOMAINS) != set(BALANCE_BASIN_KEYS):
        raise AssertionError("Map domains differ from budget domains")
    layers, rows = {}, []
    for key, label, color in DOMAINS:
        layer = gpd.read_file(specs[key].path).to_crs(4326)
        layers[key] = layer
        coast = int(layer.COAST.eq(1).sum()) if "COAST" in layer else 0
        rows.append({"key": key, "legend_label": label, "color": color,
                     "source": str(specs[key].path.relative_to(ROOT)),
                     "feature_count": len(layer), "coastal_aggregate_features": coast,
                     "interpretation": "Unchanged model integration domain, not a gauge catchment"})
    return layers, pd.DataFrame(rows)


def map_layers(ax, sea, domains, dams, bounds, inset=False):
    west, east, south, north = bounds
    ax.set_facecolor("#fbfbf8")
    if len(dams):
        dams.plot(ax=ax, color="#8c9498", markersize=2 if inset else 3,
                  alpha=0.22, zorder=1, linewidth=0)
    for key, _, color in DOMAINS:
        domains[key].boundary.plot(ax=ax, color=color,
                                   linewidth=1.1 if inset else 0.85, zorder=2)
    sea.plot(ax=ax, facecolor="#b8deec", edgecolor="#2d6078", linewidth=0.8, zorder=3)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect(1 / np.cos(np.deg2rad((south + north) / 2)))
    ax.set_axisbelow(True)
    ax.grid(color="#e0e2e2", linewidth=0.55, zorder=0)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}°E"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}°N"))
    ax.tick_params(labelsize=9 if inset else 10, length=3)
    for spine in ax.spines.values():
        spine.set_color("#667477")
        spine.set_linewidth(0.7)


def plot_station(ax, row, offset=None, text=None):
    marker, color = SYMBOLS[row.role]
    ax.scatter(row.longitude_deg_e, row.latitude_deg_n, marker=marker,
               s=41, c=color, edgecolors="white", linewidths=0.75, zorder=7)
    if offset is None:
        return None
    # Number boxes and leader lines keep text clear of boundaries and markers.
    return ax.annotate(text or str(row.map_number),
                       xy=(row.longitude_deg_e, row.latitude_deg_n),
                       xytext=offset, textcoords="offset points", fontsize=10,
                       ha="center", va="center", color="#172c35", zorder=8,
                       bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#c1c8ca", "lw": 0.5},
                       arrowprops={"arrowstyle": "-", "color": "#667477", "lw": 0.7})


def assert_separated(fig, texts):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_bbox_patch().get_window_extent(renderer) for t in texts]
    overlaps = [(texts[i].get_text(), texts[j].get_text())
                for i in range(len(boxes)) for j in range(i + 1, len(boxes))
                if boxes[i].overlaps(boxes[j])]
    if overlaps:
        raise AssertionError(f"Station-label collisions: {overlaps}")
    for box in boxes:
        if not fig.bbox.contains(box.x0, box.y0) or not fig.bbox.contains(box.x1, box.y1):
            raise AssertionError("Station label outside figure")
    return {"station_text_boxes": len(boxes), "station_label_overlaps": overlaps}


def render(sea, domains, stations, dams):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.unicode_minus": True, "pdf.fonttype": 42,
                         "svg.fonttype": "none"})
    fig = plt.figure(figsize=(12.8, 9.6), facecolor="white")
    ax = fig.add_axes([0.055, 0.075, 0.54, 0.88])
    map_layers(ax, sea, domains, dams, (29, 63, 33, 63))
    ax.set_xlabel("Longitude", labelpad=7)
    ax.set_ylabel("Latitude", labelpad=7)
    ax.set_title("Caspian Sea study domain", loc="left", fontsize=14, pad=13)
    annotations = []
    offsets = {1: (-16, 8), 2: (-16, 10), 3: (13, 10), 4: (14, -9),
               5: (-15, 8), 6: (15, -7), 7: (-15, -8)}
    for row in stations.itertuples():
        label = plot_station(ax, row, offsets.get(row.map_number))
        if label:
            annotations.append(label)
    ax.text(51.1, 41.5, "Caspian\nSea", fontsize=12, color="#28556b",
            ha="center", va="center", zorder=5)

    # Separate zoom, placed in otherwise empty southwestern map margin.
    ax.add_patch(Rectangle((48.5, 36.25), 1.7, 1.05, fill=False,
                           edgecolor="#4e5e65", linewidth=0.75, linestyle="--", zorder=6))
    inset = fig.add_axes([0.075, 0.13, 0.235, 0.19], facecolor="white", zorder=10)
    map_layers(inset, sea, domains, dams, (48.5, 50.2, 36.25, 37.3), inset=True)
    inset.set_title("Sefidrud tributary gauges", fontsize=10, loc="left", pad=5)
    inset.set_xticks([49, 50])
    inset.set_yticks([36.5, 37])
    for row in stations.loc[stations.map_number.isin([8, 9])].itertuples():
        offset = (-4, 22) if row.map_number == 8 else (34, -21)
        text = "8  Qezel Owzan" if row.map_number == 8 else "9  Shahrud"
        annotations.append(plot_station(inset, row, offset, text))

    key = fig.add_axes([0.625, 0.075, 0.36, 0.88])
    key.set_axis_off()
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.text(0, 0.985, "Runoff integration domains", fontsize=12, weight="bold", va="top")
    for i, (_, label, color) in enumerate(DOMAINS):
        y = 0.941 - i * 0.033
        key.plot([0, 0.07], [y, y], color=color, lw=2)
        key.text(0.095, y, label, va="center", fontsize=10)
    key.text(0, 0.675, "* Includes grouped coastal catchments.\nContours are model domains, not gauge catchments.",
             fontsize=8.7, color="#4d5a60", va="top", linespacing=1.45)
    key.text(0, 0.602, "River gauges", fontsize=12, weight="bold", va="top")
    notes = {2: "GRDC 2319200 / Kazhydromet 19072",
             3: "Historical upstream alternative; not the main series",
             4: "Kazhydromet 19801; downstream comparison",
             6: "Kazikumukhskoye Koysu tributary",
             8: "Qezel Owzan tributary", 9: "Shahrud tributary"}
    y = 0.559
    for row in stations.itertuples():
        marker, color = SYMBOLS[row.role]
        key.scatter(0.025, y, marker=marker, s=40, c=color, edgecolors="white", linewidths=0.5)
        key.text(0.073, y, f"{row.map_number}   {row.label}", va="center", fontsize=9.7)
        if row.map_number in notes:
            key.text(0.109, y - 0.021, notes[row.map_number], va="center", fontsize=8,
                     color="#4d5a60")
            y -= 0.054
        else:
            y -= 0.036
    key.plot([0, 0.98], [0.087, 0.087], lw=0.6, color="#c1c8ca")
    key.add_patch(Rectangle((0.0, 0.045), 0.06, 0.018, facecolor="#b8deec", edgecolor="#2d6078"))
    key.text(0.085, 0.054, "HydroLAKES sea polygon; Kara-Bogaz-Gol excluded", fontsize=8.3, va="center")
    key.scatter(0.03, 0.018, s=12, color="#8c9498", alpha=0.5)
    key.text(0.085, 0.018, "GDW dams (context; deterministic sample)", fontsize=8.3, va="center")
    qa = assert_separated(fig, annotations)
    return fig, qa


def input_paths():
    paths = [Path(__file__), ROOT / "caspian_pipeline_config.py", PATHS["caspian_polygon"],
             PATHS["grdc_inventory"], COORDINATE_PAPER, SOURCE / "README.md",
             ROOT / "data/validation/ural_kazhydromet_20261104/sources/ural_2024.pdf"]
    for path in [s.path for s in BASINS if s.key in BALANCE_BASIN_KEYS] + [PATHS["gdw_barriers"]]:
        paths.extend(path.parent.glob(path.stem + ".*"))
    return sorted(set(paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    protected = check_manifest(BASELINE)
    inputs = {str(p.relative_to(ROOT)): b.sha(p) for p in input_paths()}
    domains, domain_meta = load_domains()
    stations = station_metadata()
    sea = gpd.read_file(PATHS["caspian_polygon"]).to_crs(4326)
    dams = gpd.read_file(PATHS["gdw_barriers"], bbox=(29, 32, 64, 65)).to_crs(4326)
    original_dam_count = len(dams)
    if len(dams) > 1500:
        dams = dams.sample(1500, random_state=42).sort_index()
    fig, qa = render(sea, domains, stations, dams)
    out.mkdir(parents=True)
    for extension in ("png", "pdf", "svg"):
        kwargs = {"dpi": 300} if extension == "png" else {}
        if extension == "pdf":
            kwargs["metadata"] = {"CreationDate": None, "ModDate": None,
                                  "Title": "Caspian Sea runoff domains and river gauges"}
        fig.savefig(out / f"figure1_study_area.{extension}", **kwargs)
    plt.close(fig)
    stations.to_csv(out / "station_metadata.csv", index=False, float_format="%.12f")
    domain_meta.to_csv(out / "domain_metadata.csv", index=False)
    caption = (
        "Figure 1. Caspian Sea study area and the eight runoff integration domains used in the water budget. "
        "The HydroLAKES sea polygon excludes Kara-Bogaz-Gol. Colored boundaries are the unchanged model "
        "integration domains, not upstream gauge catchments; starred domains include grouped coastal "
        "catchments. Numbered gauges are identified in the key, with a zoom of the two Sefidrud tributary "
        "stations. Kushum is a single site represented in both GRDC and Kazhydromet; Orenburg is a historical "
        "upstream alternative, and Makhambet is a downstream comparison, not a river-mouth measurement. "
        "Other gauge records support calibration and/or observed budget terms as documented in the river "
        "metadata. The Volga annual composite represents the downstream record, not observations at every "
        "mapped site. Grey points are a deterministic sample of GDW dams shown for context.\n"
    )
    (out / "CAPTION.md").write_text(caption)
    check_manifest(BASELINE)
    if any(b.sha(ROOT / path) != digest for path, digest in inputs.items()):
        raise AssertionError("Input changed during map generation")
    audit = {"date": "2026-11-07", "purpose": "Presentation-only map replacement; v6 unchanged",
             "script": str(Path(__file__).relative_to(ROOT)), "input_sha256": inputs,
             "protected_v6_input_count": len(protected["input_sha256"]),
             "protected_v6_output_count": len(protected["output_sha256"]),
             "protected_v6_verified_before_and_after": True, "domain_count": len(domains),
             "station_count": len(stations), "dam_context_available": original_dam_count,
             "dam_context_plotted": len(dams), "dam_sampling_seed": 42, **qa,
             "output_sha256": {p.name: b.sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()

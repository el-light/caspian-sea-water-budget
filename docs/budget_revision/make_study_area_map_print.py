"""Figure 1 at its intended 160 mm publication width; original map preserved."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from docs.budget_revision import make_study_area_map as old
from docs.budget_revision import rebuild as b
from docs.budget_revision.relabel_v6_figures import BASELINE, check_manifest

WIDTH_CM = 16.0
HEIGHT_CM = 20.6
MIN_FONT_PT = 8.0


def render():
    domains, metadata = old.load_domains()
    stations = old.station_metadata()
    sea = gpd.read_file(old.PATHS["caspian_polygon"]).to_crs(4326)
    dams = gpd.read_file(old.PATHS["gdw_barriers"], bbox=(29, 32, 64, 65)).to_crs(4326)
    if len(dams) > 1500:
        dams = dams.sample(1500, random_state=42).sort_index()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "caspian-study-area-160mm"})
    fig = plt.figure(figsize=(WIDTH_CM / 2.54, HEIGHT_CM / 2.54), facecolor="white")
    ax = fig.add_axes([0.085, 0.315, 0.61, 0.635])
    old.map_layers(ax, sea, domains, dams, (29, 63, 33, 63))
    ax.set_title("Caspian Sea study domain", fontsize=11, loc="left", pad=8)
    ax.set_xlabel("Longitude", fontsize=9, labelpad=3)
    ax.set_ylabel("Latitude", fontsize=9, labelpad=3)
    ax.tick_params(labelsize=8)
    ax.set_xticks([30, 40, 50, 60])
    ax.set_yticks([35, 40, 45, 50, 55, 60])
    labels = []
    offsets = {1: (-11, 6), 2: (-12, 7), 3: (10, 9), 4: (10, -8),
               5: (-11, 6), 6: (11, -6), 7: (-11, -6)}
    for row in stations.itertuples():
        label = old.plot_station(ax, row, offsets.get(row.map_number))
        if label is not None:
            label.set_fontsize(8.5)
            labels.append(label)
    ax.text(51.4, 41.2, "Caspian\nSea", color="#28556b", fontsize=9,
            ha="center", va="center", zorder=6)
    ax.add_patch(Rectangle((48.5, 36.25), 1.7, 1.05, fill=False,
                           edgecolor="#4e5e65", linewidth=0.65, linestyle="--", zorder=6))
    inset = fig.add_axes([0.12, 0.35, 0.27, 0.14], zorder=10)
    old.map_layers(inset, sea, domains, dams, (48.4, 50.4, 36.2, 37.45), inset=True)
    inset.set_title("Sefidrud gauges", fontsize=8, loc="left", pad=3)
    inset.set_xticks([49, 50])
    inset.set_yticks([])
    inset.tick_params(labelsize=8)
    for row in stations.loc[stations.map_number.isin([8, 9])].itertuples():
        offset = (0, 16) if row.map_number == 8 else (11, -16)
        label = old.plot_station(inset, row, offset)
        label.set_fontsize(8.5)
        labels.append(label)

    legend = fig.add_axes([0.73, 0.32, 0.265, 0.63])
    legend.set_axis_off()
    legend.set_xlim(0, 1)
    legend.set_ylim(0, 1)
    legend.text(0, 0.98, "Runoff domains", fontsize=9.2, weight="bold", va="top")
    names = ["Volga", "Ural + region*", "Emba region*", "Terek", "Sulak / coast*",
             "Kura-Aras", "Sefidrud", "Atrek region*"]
    for i, ((_, _, color), label) in enumerate(zip(old.DOMAINS, names)):
        y = 0.914 - i * 0.065
        legend.plot([0, 0.12], [y, y], color=color, lw=1.6)
        legend.text(0.17, y, label, fontsize=8.2, va="center")
    legend.text(0, 0.40, "* Includes adjacent\ncoastal catchments.\nModel domains, not\ngauge catchments.",
                fontsize=8, va="top", color="#4d5a60", linespacing=1.35)
    legend.add_patch(Rectangle((0.0, 0.23), 0.12, 0.023, facecolor="#b8deec", edgecolor="#2d6078"))
    legend.text(0.17, 0.241, "Caspian Sea", fontsize=8.2, va="center")
    legend.text(0, 0.202, "HydroLAKES polygon;\nKara-Bogaz-Gol\nexcluded.", fontsize=8,
                va="top", color="#4d5a60", linespacing=1.35)
    legend.scatter(0.06, 0.075, s=8, color="#8c9498", alpha=0.5)
    legend.text(0.17, 0.075, "GDW dams", fontsize=8.2, va="center")
    legend.text(0, 0.040, "Sample for context", fontsize=8, va="top", color="#4d5a60")

    key = fig.add_axes([0.065, 0.025, 0.92, 0.25])
    key.set_axis_off()
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.text(0, 0.98, "River gauges", fontsize=10, weight="bold", va="top")
    display = {
        1: ("Volga: Volgograd Power Plant", "GRDC calibration gauge"),
        2: ("Ural: Kushum", "GRDC 2319200 / Kazhydromet 19072"),
        3: ("Ural: Orenburg", "Historical upstream alternative"),
        4: ("Ural: Makhambet", "Kazhydromet 19801; comparison"),
        5: ("Terek: Vladikavkaz", "Headwater calibration gauge"),
        6: ("Sulak: Guerguebil", "Kazikumukhskoye Koysu tributary"),
        7: ("Kura-Aras: Surra", "Observed budget / calibration gauge"),
        8: ("Sefidrud: Gilvan", "Qezel Owzan tributary"),
        9: ("Sefidrud: Looshan", "Shahrud tributary"),
    }
    for row in stations.itertuples():
        left = row.map_number <= 5
        x = 0 if left else 0.52
        position = row.map_number - 1 if left else row.map_number - 6
        y = 0.80 - position * 0.165
        marker, color = old.SYMBOLS[row.role]
        key.scatter(x + 0.012, y, marker=marker, s=22, c=color)
        name, note = display[row.map_number]
        key.text(x + 0.042, y, f"{row.map_number}  {name}", fontsize=8.2, va="center")
        key.text(x + 0.066, y - 0.065, note, fontsize=8, va="center", color="#4d5a60")
    qa = old.assert_separated(fig, labels)
    # All drawn text must meet the minimum at the PDF's native page size.
    from matplotlib.text import Text
    text = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    minimum = min(t.get_fontsize() for t in text)
    if minimum < MIN_FONT_PT:
        raise AssertionError(f"Text below {MIN_FONT_PT} pt: {minimum}")
    renderer = fig.canvas.get_renderer()
    for t in text:
        box = t.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
            raise AssertionError(f"Clipped text: {t.get_text()}")
    qa.update({"width_cm": WIDTH_CM, "height_cm": HEIGHT_CM,
               "minimum_text_pt_at_160mm": minimum,
               "minimum_text_pt_at_159mm": minimum * 15.9 / WIDTH_CM})
    return fig, qa, metadata, stations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(out)
    check_manifest(BASELINE)
    paths = old.input_paths() + [Path(__file__), Path(old.__file__)]
    inputs = {str(p.relative_to(ROOT)): b.sha(p) for p in set(paths)}
    fig, qa, domains, stations = render()
    out.mkdir(parents=True)
    for ext in ("pdf", "png", "svg"):
        options = {"dpi": 450} if ext == "png" else {}
        if ext == "pdf":
            options["metadata"] = {"CreationDate": None, "ModDate": None}
        if ext == "svg":
            options["metadata"] = {"Date": None}
        fig.savefig(out / f"figure1_study_area_160mm.{ext}", **options)
    plt.close(fig)
    (out / "README.md").write_text(
        "# Figure 1 at publication size\n\n"
        "Native width 160 mm, height 206 mm. Place at 159-160 mm width without cropping. "
        "Minimum text is 8 pt at 160 mm (7.95 pt at 159 mm); the old 12.8-inch artwork "
        "required roughly half-size reduction. This layout places the gauge key below the map.\n\n"
        "All spatial data, gauge identities and polygon selection are unchanged. "
        "The v6 budget, original map and manuscript are not edited. "
        "Use the existing revised manuscript caption; the legend still distinguishes "
        "model integration domains from gauge catchments.\n")
    check_manifest(BASELINE)
    if any(b.sha(ROOT / p) != h for p, h in inputs.items()):
        raise AssertionError("Input changed")
    audit = {"date": "2026-11-07", **qa, "domain_count": len(domains),
             "station_count": len(stations), "v6_unchanged": True, "input_sha256": inputs,
             "output_sha256": {p.name: b.sha(p) for p in sorted(out.iterdir())}}
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()

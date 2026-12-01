"""Presentation-only rerun of the immutable v6 calculation.

Only exact matplotlib Text strings are translated. No numeric inputs, plotted
arrays, fitted parameters, or table-writing functions are changed. The original
runner and all earlier output folders remain protected by their hashes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from docs.budget_revision import rebuild as b
from docs.budget_revision import rebuild_v5 as v5
from docs.budget_revision import rebuild_v6 as v6
from docs.budget_revision import ural_revision as u

BASELINE = ROOT / "output/budget_revision_20261105_v6"
LABELS = {
    "Unadjusted (v5)": "Unadjusted model",
    "Frozen v4 model (independent check)": "Runoff model calibrated 1979–1988",
    "v5 observation-first budget term": "Budget term (published data; six months estimated)",
    "(a) Ural at Kushum: published discharge and frozen reconstruction":
        "(a) Ural at Kushum: published discharge and runoff model",
    "(a) Working water budget": "(a) Caspian Sea water budget",
    "(a) Annual residual after river repairs": "(a) Annual water-budget residual",
    "Repaired non-Volga working estimate": "Other-river inflow used in the budget",
    "Before repairs": "Earlier river estimates",
    "Frozen reconstruction (check)": "Runoff reconstruction (calibrated 1979–2010)",
    "(a) Main Volga series and independent reconstruction":
        "(a) Volga composite and runoff reconstruction",
}


@contextmanager
def publication_labels():
    """Translate exact display strings before Matplotlib computes their layout."""
    from matplotlib.text import Text

    original = Text.set_text
    counts = Counter()

    def set_text(instance, value):
        if isinstance(value, str) and value in LABELS:
            counts[value] += 1
            value = LABELS[value]
        return original(instance, value)

    Text.set_text = set_text
    try:
        yield counts
    finally:
        Text.set_text = original


def hashes(folder):
    return {str(p.relative_to(folder)): b.sha(p)
            for p in sorted(folder.rglob("*")) if p.is_file()}


def check_manifest(folder):
    audit = json.loads((folder / "audit.json").read_text())
    for name, expected in audit["input_sha256"].items():
        if b.sha(ROOT / name) != expected:
            raise AssertionError(f"Protected input changed: {name}")
    for name, expected in audit["output_sha256"].items():
        if b.sha(folder / name) != expected:
            raise AssertionError(f"Protected output changed: {name}")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")

    baseline_audit = check_manifest(BASELINE)
    before = hashes(BASELINE)
    captured = []
    original_build = u.build
    original_argv = sys.argv

    def capture_ural(*args, **kwargs):
        result = original_build(*args, **kwargs)
        captured.append(result)
        return result

    try:
        u.build = capture_ural
        sys.argv = [str(Path(v6.__file__)), "--out", str(out),
                    "--bootstrap", str(baseline_audit["bootstrap_replicates"])]
        with publication_labels() as counts:
            v6.main()
            if len(captured) != 1:
                raise AssertionError("Expected one unmodified Ural build")
            # v6 carries this figure forward from v5. Redraw from the same
            # full-precision objects, not rounded output CSVs.
            result = captured[0]
            v5.render_ural(out, result[3], result[4], result[6])
    finally:
        u.build = original_build
        sys.argv = original_argv

    if set(counts) != set(LABELS):
        raise AssertionError(f"Unused display replacements: {set(LABELS) - set(counts)}")
    after = hashes(BASELINE)
    if before != after:
        raise AssertionError("Original v6 folder changed")
    csv_names = sorted(name for name in before if name.endswith(".csv"))
    new_csv_names = sorted(str(p.relative_to(out)) for p in out.rglob("*.csv"))
    if csv_names != new_csv_names:
        raise AssertionError("CSV inventory changed")
    for name in csv_names + ["REPORT.md", "checks.json"]:
        if b.sha(out / name) != before[name]:
            raise AssertionError(f"Non-presentation result changed: {name}")
    check_manifest(BASELINE)

    # The first audit records the calculation pass, before the carried Ural
    # figure was redrawn. Keep it openly as a historical record, not a manifest
    # of the final figures; audit.json below is the final manifest.
    shutil.copy2(out / "audit.json", out / "audit_calculation_pass.json")
    shutil.copy2(__file__, out / "reproducibility/relabel_v6_figures.py")
    final_audit = json.loads((out / "audit.json").read_text())
    final_audit["input_sha256"][str(Path(__file__).relative_to(ROOT))] = b.sha(Path(__file__))
    changed_figures = {
        name: {"original_sha256": before[name], "new_sha256": b.sha(out / name)}
        for name in before if name.startswith("figures/") and b.sha(out / name) != before[name]
    }
    presentation = {
        "date": "2026-11-05", "revision": "v6_labels1", "calculation_version": "v6",
        "baseline": str(BASELINE.relative_to(ROOT)),
        "baseline_audit_sha256": before["audit.json"],
        "all_original_v6_files_unchanged": True,
        "all_csvs_byte_identical": True, "csv_count": len(csv_names),
        "csv_sha256": {name: before[name] for name in csv_names},
        "report_and_checks_byte_identical": True,
        "label_replacements": LABELS, "replacement_counts": dict(counts),
        "changed_figure_hashes": changed_figures,
        "numeric_algorithm_changed": False,
        "method": "Scoped exact Text.set_text translation; original v6 runner; Ural redraw from its unchanged full-precision build result.",
        "historical_audit": "audit_calculation_pass.json is the pre-Ural-redraw calculation-pass record, not the final manifest.",
        "captions_note": "figure_captions.csv is deliberately byte-identical archival metadata and retains internal wording; use the reviewed professor-package captions for publication.",
        "package_modified": False,
    }
    (out / "presentation_revision.json").write_text(json.dumps(presentation, indent=2, ensure_ascii=False) + "\n")
    (out / "PRESENTATION_README.md").write_text(
        "# v6: publication-label revision\n\n"
        "5 November 2026. Calculations, all 38 CSVs, REPORT.md and checks.json are unchanged.\n"
        "Only display wording and the associated figure layout have changed. No old output was modified.\n\n"
        "New figures: `figures/` (seven PNGs, seven SVGs, and one five-page PDF).\n"
        "The original runner remains untouched because earlier audits protect its hash.\n"
        "The Volga legend now states its 1979–2010 calibration period, without calling the entire plotted period independent.\n\n"
        "Reproduce: `/opt/miniconda3/envs/ds/bin/python -B docs/budget_revision/relabel_v6_figures.py --out NEW_FOLDER`.\n"
        "Use `audit.json` as the final manifest. `audit_calculation_pass.json` preserves the intermediate calculation-pass record; its Ural figure hashes predate the redraw.\n"
        "`presentation_revision.json` lists every label replacement and the original/new figure hashes.\n"
        "`figure_captions.csv` remains unchanged archival metadata, not revised publication wording.\n\n"
        "No professor package, email, manuscript, source data, or git commit was changed by this runner.\n"
    )
    final_audit["presentation_revision"] = "presentation_revision.json"
    final_audit["output_sha256"] = {
        str(p.relative_to(out)): b.sha(p) for p in sorted(out.rglob("*"))
        if p.is_file() and p != out / "audit.json"
    }
    (out / "audit.json").write_text(json.dumps(final_audit, indent=2, allow_nan=False) + "\n")
    check_manifest(out)
    print(f"Verified {len(csv_names)} byte-identical CSVs; figures: {out / 'figures'}")


if __name__ == "__main__":
    main()

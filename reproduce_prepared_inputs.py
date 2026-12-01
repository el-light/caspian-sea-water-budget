"""Reproduce analysis outputs from the prepared project inputs in one run.

Usage:
    python reproduce_prepared_inputs.py
    python reproduce_prepared_inputs.py --documents

The full-budget/publication workflow is blocked until the scientific evidence
gaps are resolved. For safe checks use python verify_methodology.py instead.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ANALYSIS_SCRIPTS = (
    "build_caspian_optimized_pipeline.py",
    "analyze_caspian_component_drivers.py",
    "validate_water_balance_semantics.py",
    "methodology_enhancements.py",
    "make_caspian_article_figures.py",
    "generate_input_hashes.py",
)


def main() -> None:
    # Guard BEFORE any builder can overwrite the original publication outputs.
    # Numeric completeness alone does not validate a sea-boundary water balance.
    from verify_methodology import require_full_attribution
    require_full_attribution()
    for script in ANALYSIS_SCRIPTS:
        print(f"\n[{script}]", flush=True)
        subprocess.run([sys.executable, script], cwd=ROOT, check=True)
    if "--documents" in sys.argv[1:]:
        print("\n[make_document_pdfs.py paper]", flush=True)
        subprocess.run([sys.executable, "make_document_pdfs.py", "paper"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

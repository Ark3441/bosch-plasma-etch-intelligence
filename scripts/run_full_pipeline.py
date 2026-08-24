"""Run the complete compact process, model, diagnostic, and notebook pipeline."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bosch-etch-matplotlib")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bosch_etch.cycles import run_cycle_pipeline
from bosch_etch.diagnostics import run_diagnostic_pipeline
from bosch_etch.modeling import run_cycle_augmented_benchmark, run_modeling_pipeline
from bosch_etch.oes import run_available_oes_pipeline


def run_script(name: str, *arguments: str) -> None:
    command = [sys.executable, str(PROJECT_ROOT / "scripts" / name), *arguments]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-oes", action="store_true", help="Skip optional multi-GiB OES extraction")
    parser.add_argument("--skip-notebooks", action="store_true")
    args = parser.parse_args()

    print("[1/6] Measurement and aggregate process features")
    run_script("run_phase1_pipeline.py")
    print("[2/6] 100-cycle reference grid and cycle stability features")
    run_cycle_pipeline()
    print("[3/6] Lot-group nested cross-validation")
    run_modeling_pipeline()
    run_cycle_augmented_benchmark()
    print("[4/6] Residual and process-deviation diagnostics")
    run_diagnostic_pipeline()
    print("[5/6] OES chunk features")
    if args.skip_oes:
        print("[SKIP] OES requested by command-line flag")
    else:
        features, _ = run_available_oes_pipeline()
        print(f"[OES] extracted wafer groups: {len(features)}")
    print("[6/6] Build and execute notebooks")
    if args.skip_notebooks:
        print("[SKIP] notebooks requested by command-line flag")
    else:
        run_script("build_notebooks.py")
        run_script("build_phase2_notebooks.py")
        run_script("update_metric_profile_notebooks.py")
        run_script("execute_notebooks.py")
    print("[DONE] Full project pipeline completed")


if __name__ == "__main__":
    main()

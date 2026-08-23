"""Extract chunked OES features from all locally available day files."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bosch_etch.oes import run_available_oes_pipeline


if __name__ == "__main__":
    features, manifest = run_available_oes_pipeline()
    print(manifest[["file", "size_mib", "local_size_matches"]].to_string(index=False))
    print(f"\nExtracted OES feature rows: {len(features)}")


"""Build the compact deliverable ZIP while excluding multi-GiB OES raw days."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT.parent / "BOSCH_Plasma_Etch_Intelligence_Metric_Profile.zip"
MANIFEST = PROJECT_ROOT / "reports" / "tables" / "release_manifest.csv"


def excluded(relative: Path) -> bool:
    parts = relative.parts
    is_raw_download_temp = (
        parts[:2] == ("data", "raw")
        and (relative.name.startswith(".Day_") or ".part" in relative.name)
    )
    return (
        any(part in {"__pycache__", ".ipynb_checkpoints", ".matplotlib", ".venv", ".git"} for part in parts)
        or relative.match("data/raw/Day_*.nc")
        or is_raw_download_temp
        or relative == Path("reports/tables/release_manifest.csv")
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def collect() -> list[Path]:
    return sorted(
        path
        for path in PROJECT_ROOT.rglob("*")
        if path.is_file() and not excluded(path.relative_to(PROJECT_ROOT))
    )


def main() -> None:
    files = collect()
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["relative_path", "size_bytes", "sha256"])
        for path in files:
            writer.writerow([path.relative_to(PROJECT_ROOT).as_posix(), path.stat().st_size, sha256(path)])
    files = collect() + [MANIFEST]

    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
        for path in sorted(files):
            archive.write(path, arcname=f"bosch_plasma_etch_intelligence/{path.relative_to(PROJECT_ROOT).as_posix()}")

    result = {
        "status": "PASS",
        "zip_file": OUTPUT.name,
        "zip_size_bytes": OUTPUT.stat().st_size,
        "zip_sha256": sha256(OUTPUT),
        "included_file_count": len(files),
        "excluded_large_oes_day_files": [path.name for path in sorted((PROJECT_ROOT / "data" / "raw").glob("Day_*.nc"))],
        "large_oes_retrieval": "scripts/download_core_data.py --oes-day YYYY-MM-DD or --all-oes",
    }
    sidecar = OUTPUT.with_suffix(".release.json")
    sidecar.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

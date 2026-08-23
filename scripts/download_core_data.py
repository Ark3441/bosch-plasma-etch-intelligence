"""Download and verify the public Zenodo BOSCH plasma-etch dataset files.

The default download is the compact core set. Use --oes-day YYYY-MM-DD for one
daily OES file or --all-oes for the full ~7.36 GiB OES collection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request


RECORD_ID = "17122442"
RECORD_URL = f"https://zenodo.org/records/{RECORD_ID}"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"

CORE_FILES = {
    "Readme.pdf": (359_703, "f9a9bd323bd9e227a486249a631e8468"),
    "Wafer_layout.pdf": (25_434, "9bb916f316fadb02caad704f7cb2f09d"),
    "Lot_status.xlsx": (11_954, "339beca13f321dc3af244bf2d2ce284c"),
    "Si_Oxide_etch_89_points.csv": (647_752, "446e75b040eea37b634eeb8f763a62fc"),
    "Si_Oxide_etch_9_points.csv": (46_954, "78515caf25e29e558e1859b92f8a4827"),
    "Dictionary_process.nc": (88_084, "0dde5a3a913eb1fa8512ef2f8748fb34"),
    "Process_data.nc": (8_819_467, "4567d24ec2125102a2e5129203ba31fa"),
    "Dictionary_OES.nc": (89_920, "e7979670371604ff6f46d75dc3221cb0"),
}

OPTIONAL_OES_FILES = {
    "Day_2024_07_09.nc": (817_503_133, "1632b5b67f52cc8e8a53191777a330b7"),
}


def oes_manifest_from_record(raw_dir: Path) -> dict[str, tuple[int, str]]:
    metadata_path = raw_dir / "zenodo_record_17122442.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        request = urllib.request.Request(API_URL, headers={"User-Agent": "bosch-etch-project/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            metadata = json.load(response)
    manifest: dict[str, tuple[int, str]] = {}
    for item in metadata["files"]:
        name = item["key"]
        if name.startswith("Day_") and name.endswith(".nc"):
            manifest[name] = (int(item["size"]), str(item["checksum"]).replace("md5:", ""))
    return manifest


def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid(path: Path, expected_size: int, expected_md5: str) -> bool:
    return (
        path.exists()
        and path.stat().st_size == expected_size
        and md5sum(path) == expected_md5
    )


def download_file(name: str, expected_size: int, expected_md5: str, raw_dir: Path) -> None:
    destination = raw_dir / name
    if is_valid(destination, expected_size, expected_md5):
        print(f"[OK] {name} already exists and passed MD5 verification")
        return

    url = f"{RECORD_URL}/files/{name}?download=1"
    request = urllib.request.Request(url, headers={"User-Agent": "bosch-etch-project/1.0"})
    partial = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.md5()
    received = 0

    print(f"[DOWNLOAD] {name}")
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
            digest.update(chunk)
            received += len(chunk)

    if received != expected_size or digest.hexdigest() != expected_md5:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Verification failed for {name}: size={received}, md5={digest.hexdigest()}"
        )
    os.replace(partial, destination)
    print(f"[OK] {name}: {received:,} bytes, md5={expected_md5}")


def save_record_metadata(raw_dir: Path) -> None:
    request = urllib.request.Request(API_URL, headers={"User-Agent": "bosch-etch-project/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        metadata = json.load(response)
    output = raw_dir / "zenodo_record_17122442.json"
    output.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] metadata saved: {output.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    oes_group = parser.add_mutually_exclusive_group()
    oes_group.add_argument(
        "--include-one-oes",
        action="store_true",
        help="backward-compatible alias for --oes-day 2024-07-09",
    )
    oes_group.add_argument("--oes-day", metavar="YYYY-MM-DD")
    oes_group.add_argument("--all-oes", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest = dict(CORE_FILES)
    if args.include_one_oes:
        manifest.update(OPTIONAL_OES_FILES)
    elif args.oes_day or args.all_oes:
        all_oes = oes_manifest_from_record(raw_dir)
        if args.all_oes:
            manifest.update(all_oes)
        else:
            requested_name = f"Day_{args.oes_day.replace('-', '_')}.nc"
            if requested_name not in all_oes:
                available = ", ".join(sorted(name[4:14].replace("_", "-") for name in all_oes))
                raise SystemExit(f"Unknown OES day {args.oes_day}. Available: {available}")
            manifest[requested_name] = all_oes[requested_name]

    for name, (size, checksum) in manifest.items():
        download_file(name, size, checksum, raw_dir)
    save_record_metadata(raw_dir)

    total = sum((raw_dir / name).stat().st_size for name in manifest)
    print(f"[DONE] verified {len(manifest)} files ({total / 1024**2:.2f} MiB)")


if __name__ == "__main__":
    main()

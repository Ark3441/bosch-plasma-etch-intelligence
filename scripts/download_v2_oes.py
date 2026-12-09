"""Download a prespecified three-lot OES pilot; preserve core source metadata."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from download_core_data import download_file, oes_manifest_from_record
raw=Path(__file__).resolve().parents[1]/'data/raw'
manifest=oes_manifest_from_record(raw)
for day in ['2024_07_02','2024_07_05','2024_07_09']:
    name=f'Day_{day}.nc'
    download_file(name,*manifest[name],raw)

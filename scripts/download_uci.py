from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve
import zipfile

URL = "https://archive.ics.uci.edu/static/public/432/news%2Bpopularity%2Bin%2Bmultiple%2Bsocial%2Bmedia%2Bplatforms.zip"

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "newspop.zip"
    print("Downloading the UCI News Popularity dataset...")
    urlretrieve(URL, archive)
    target = raw / "newspop"
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    print(f"Extracted to {target}")

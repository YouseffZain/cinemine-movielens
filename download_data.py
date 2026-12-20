"""Download and extract the MovieLens 1M dataset into data/ml-1m/."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
REQUIRED_FILES = ("ratings.dat", "users.dat", "movies.dat")


def download_movielens_1m(base_dir: Path | None = None) -> Path:
    """Download and extract MovieLens 1M if not already present."""
    root = base_dir or Path(__file__).resolve().parent
    data_dir = root / "data"
    ml_dir = data_dir / "ml-1m"
    zip_path = data_dir / "ml-1m.zip"

    data_dir.mkdir(parents=True, exist_ok=True)

    if all((ml_dir / fname).exists() for fname in REQUIRED_FILES):
        print(f"[download_data] MovieLens 1M already present at {ml_dir}")
    else:
        if not zip_path.exists():
            print(f"[download_data] Downloading {ML1M_URL} -> {zip_path} ...")
            urllib.request.urlretrieve(ML1M_URL, zip_path)
            print(f"[download_data] Download complete ({zip_path.stat().st_size:,} bytes)")
        else:
            print(f"[download_data] Found existing archive at {zip_path}")

        print(f"[download_data] Extracting to {data_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

    print("[download_data] Verification:")
    for fname in REQUIRED_FILES:
        fpath = ml_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Expected file missing after extraction: {fpath}")
        with fpath.open("rb") as fh:
            line_count = sum(1 for _ in fh)
        print(f"  - {fname}: {line_count:,} lines ({fpath.stat().st_size:,} bytes)")

    return ml_dir


if __name__ == "__main__":
    download_movielens_1m()

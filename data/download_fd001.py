from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import ensure_fd001_available


def main() -> None:
    parser = argparse.ArgumentParser(description="Download or verify NASA C-MAPSS FD001 files.")
    parser.add_argument("--subset", default="FD001")
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "data"
    dataset_paths = ensure_fd001_available(
        data_dir=data_dir,
        subset=args.subset,
        download_urls=[
            "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
            "https://data.nasa.gov/download/ff5v-kuh6/application/zip",
        ],
        required_files=["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"],
    )
    for name, path in dataset_paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()


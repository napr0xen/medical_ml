"""CLI: download (checksum-verified) and preprocess all datasets.

    python scripts/prepare_data.py            # download + build
    python scripts/prepare_data.py --skip-download
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import download, preprocessing  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    if not args.skip_download:
        download.download_all()
    m = preprocessing.build()
    print("response rows:", m["quality"]["response"]["rows"], "| compounds:", m["quality"]["compounds_total"],
          "| cell lines:", m["quality"]["response"]["cell_lines"])


if __name__ == "__main__":
    main()

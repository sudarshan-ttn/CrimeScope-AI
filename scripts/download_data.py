#!/usr/bin/env python3
"""Download Chicago Crime Dataset from the open data portal."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.ml.data_loader import download_chicago_crimes
from backend.utils.logging_utils import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Download Chicago Crime data")
    parser.add_argument("--limit", type=int, default=None, help="Max rows to download")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    args = parser.parse_args()
    path = download_chicago_crimes(output_path=args.output, limit=args.limit)
    print(f"Downloaded to {path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CLI prediction helper."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.ml.predictor import get_predictor
from backend.utils.logging_utils import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--crimes-last-week", type=float, default=10)
    args = parser.parse_args()

    predictor = get_predictor()
    result = predictor.predict(
        {
            "latitude": args.lat,
            "longitude": args.lon,
            "crimes_last_week": args.crimes_last_week,
        }
    )
    # Drop non-serialisable bits for display
    out = {k: v for k, v in result.items() if k != "shap"}
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()

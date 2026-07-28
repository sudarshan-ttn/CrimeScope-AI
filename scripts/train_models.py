#!/usr/bin/env python3
"""Train CrimeScope AI models end-to-end."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.database.session import init_db
from backend.ml.pipeline import run_training_pipeline
from backend.utils.logging_utils import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Train hotspot models")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--threshold", type=int, default=None)
    parser.add_argument("--grid-size", type=int, default=None)
    parser.add_argument(
        "--search",
        choices=["none", "grid", "randomized"],
        default=None,
    )
    args = parser.parse_args()

    init_db()
    result = run_training_pipeline(
        grid_size_meters=args.grid_size,
        hotspot_threshold=args.threshold,
        max_rows=args.max_rows,
        hyperparameter_search=args.search,
    )
    print(result["message"])
    print(f"Best model: {result['best_model']}  score={result['best_score']:.4f}")
    print(f"Run ID: {result['run_id']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate a realistic synthetic Chicago crime sample for offline demos."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.config import get_config
from backend.utils.helpers import ensure_dir
from backend.utils.logging_utils import setup_logging, get_logger

logger = get_logger(__name__)

PRIMARY_TYPES = [
    "THEFT",
    "BATTERY",
    "CRIMINAL DAMAGE",
    "ASSAULT",
    "DECEPTIVE PRACTICE",
    "OTHER OFFENSE",
    "NARCOTICS",
    "BURGLARY",
    "MOTOR VEHICLE THEFT",
    "ROBBERY",
    "HOMICIDE",
    "CRIMINAL TRESPASS",
]

LOCATIONS = [
    "STREET",
    "RESIDENCE",
    "APARTMENT",
    "SIDEWALK",
    "PARKING LOT",
    "SMALL RETAIL STORE",
    "RESTAURANT",
    "GAS STATION",
]


def generate(n: int = 25000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cfg = get_config()
    bounds = cfg.data.bounds

    # Tight hotspot centres so grid-weeks exceed the labelling threshold
    centres = np.array(
        [
            [41.8781, -87.6298],
            [41.8500, -87.6500],
            [41.9200, -87.7000],
            [41.7800, -87.7000],
            [41.9500, -87.6500],
            [41.7500, -87.6000],
            [41.8800, -87.7500],
            [41.8300, -87.6200],
        ]
    )

    rows = []
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2024-12-31")
    span_days = (end - start).days

    for i in range(n):
        centre = centres[rng.integers(0, len(centres))]
        # Strong concentration in hotspot cells (~80%)
        if rng.random() < 0.80:
            lat = centre[0] + rng.normal(0, 0.0035)
            lon = centre[1] + rng.normal(0, 0.0035)
        else:
            lat = rng.uniform(bounds["lat_min"], bounds["lat_max"])
            lon = rng.uniform(bounds["lon_min"], bounds["lon_max"])

        lat = float(np.clip(lat, bounds["lat_min"], bounds["lat_max"]))
        lon = float(np.clip(lon, bounds["lon_min"], bounds["lon_max"]))

        day = start + pd.Timedelta(days=int(rng.integers(0, span_days)))
        # Night-time bias
        hour = int(rng.choice(range(24), p=_hour_probs()))
        ts = day + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60)))

        ptype = rng.choice(PRIMARY_TYPES, p=_type_probs())
        district = int(np.clip((lat - bounds["lat_min"]) * 40, 1, 25))
        community = int(np.clip((lon - bounds["lon_min"]) * 80, 1, 77))

        rows.append(
            {
                "Case Number": f"JC{i:07d}",
                "Date": ts.strftime("%m/%d/%Y %I:%M:%S %p"),
                "Primary Type": ptype,
                "Description": f"{ptype} - SYNTHETIC",
                "Location Description": rng.choice(LOCATIONS),
                "Arrest": bool(rng.random() < 0.22),
                "Domestic": bool(rng.random() < 0.15),
                "Beat": int(rng.integers(100, 2500)),
                "District": district,
                "Ward": int(rng.integers(1, 50)),
                "Community Area": community,
                "Latitude": lat,
                "Longitude": lon,
                "Year": ts.year,
                "Updated On": ts.strftime("%m/%d/%Y %I:%M:%S %p"),
            }
        )

    return pd.DataFrame(rows)


def _hour_probs():
    raw = np.array(
        [0.03, 0.02, 0.02, 0.02, 0.02, 0.03, 0.04, 0.05, 0.05, 0.04, 0.04, 0.05,
         0.05, 0.05, 0.05, 0.05, 0.06, 0.07, 0.07, 0.06, 0.05, 0.05, 0.04, 0.04]
    )
    return raw / raw.sum()


def _type_probs():
    raw = np.array([0.22, 0.16, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.05, 0.04, 0.01, 0.04])
    return raw / raw.sum()


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = get_config()
    out = Path(cfg.data.raw_path)
    ensure_dir(out.parent)
    df = generate(n=args.n, seed=args.seed)
    df.to_csv(out, index=False)
    logger.info("Wrote %s synthetic crimes to %s", len(df), out)
    print(f"Generated {len(df):,} rows → {out}")


if __name__ == "__main__":
    main()

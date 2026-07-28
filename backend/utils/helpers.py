"""CrimeScope AI – General helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: str | Path) -> None:
    """Write JSON to disk."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)


def load_json(path: str | Path, default: Optional[Any] = None) -> Any:
    """Load JSON from disk, returning default if missing."""
    p = Path(path)
    if not p.exists():
        return default
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def risk_level_from_probability(probability: float) -> Dict[str, Any]:
    """Map hotspot probability to risk tier."""
    from backend.utils.constants import RISK_LEVELS

    for key, meta in RISK_LEVELS.items():
        if meta["min"] <= probability < meta["max"]:
            return {"key": key, **meta}
    return {"key": "critical", **RISK_LEVELS["critical"]}


def recommendations_for_probability(probability: float) -> list:
    """Return rule-based recommendations for a probability."""
    if probability >= 0.85:
        return [
            "Deploy rapid-response patrol units immediately",
            "Increase surveillance and CCTV monitoring",
            "Coordinate with district commander for tactical deployment",
            "Monitor repeat offender activity in the area",
        ]
    if probability >= 0.70:
        return [
            "Increase patrol frequency during peak hours",
            "Install or activate CCTV cameras",
            "Improve street lighting in dark corridors",
            "Conduct community awareness campaign",
        ]
    if probability >= 0.50:
        return [
            "Schedule additional foot patrols on weekends",
            "Review recent crime patterns with beat officers",
            "Engage local businesses for neighborhood watch",
        ]
    return [
        "Maintain standard patrol schedule",
        "Continue community engagement programs",
        "Monitor trend for early warning signals",
    ]

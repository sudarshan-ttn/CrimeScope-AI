"""CrimeScope AI – Shared constants."""

from __future__ import annotations

# Violent crime categories (Chicago Primary Type)
VIOLENT_CRIMES = {
    "HOMICIDE",
    "CRIMINAL SEXUAL ASSAULT",
    "ROBBERY",
    "BATTERY",
    "ASSAULT",
    "KIDNAPPING",
    "HUMAN TRAFFICKING",
}

PROPERTY_CRIMES = {
    "BURGLARY",
    "THEFT",
    "MOTOR VEHICLE THEFT",
    "ARSON",
    "CRIMINAL DAMAGE",
    "CRIMINAL TRESPASS",
}

RISK_LEVELS = {
    "low": {"min": 0.0, "max": 0.35, "color": "#22c55e", "label": "Low"},
    "moderate": {"min": 0.35, "max": 0.55, "color": "#eab308", "label": "Moderate"},
    "high": {"min": 0.55, "max": 0.75, "color": "#f97316", "label": "High"},
    "critical": {"min": 0.75, "max": 1.01, "color": "#ef4444", "label": "Critical"},
}

RECOMMENDATION_RULES = [
    {
        "condition": "probability >= 0.85",
        "actions": [
            "Deploy rapid-response patrol units immediately",
            "Increase surveillance and CCTV monitoring",
            "Coordinate with district commander for tactical deployment",
            "Monitor repeat offender activity in the area",
        ],
    },
    {
        "condition": "probability >= 0.70",
        "actions": [
            "Increase patrol frequency during peak hours",
            "Install or activate CCTV cameras",
            "Improve street lighting in dark corridors",
            "Conduct community awareness campaign",
        ],
    },
    {
        "condition": "probability >= 0.50",
        "actions": [
            "Schedule additional foot patrols on weekends",
            "Review recent crime patterns with beat officers",
            "Engage local businesses for neighborhood watch",
        ],
    },
    {
        "condition": "probability < 0.50",
        "actions": [
            "Maintain standard patrol schedule",
            "Continue community engagement programs",
            "Monitor trend for early warning signals",
        ],
    },
]

REQUIRED_COLUMNS = [
    "Case Number",
    "Date",
    "Primary Type",
    "Description",
    "Location Description",
    "Arrest",
    "Domestic",
    "Beat",
    "District",
    "Ward",
    "Community Area",
    "Latitude",
    "Longitude",
    "Year",
    "Updated On",
]

SEASON_MAP = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Fall",
    10: "Fall",
    11: "Fall",
}

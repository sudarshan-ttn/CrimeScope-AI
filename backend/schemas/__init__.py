"""Pydantic request/response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: datetime
    model_loaded: bool


class TrainRequest(BaseModel):
    grid_size_meters: Optional[int] = None
    hotspot_threshold: Optional[int] = None
    max_rows: Optional[int] = None
    hyperparameter_search: Optional[str] = None
    models: Optional[List[str]] = None


class TrainResponse(BaseModel):
    run_id: str
    status: str
    best_model: Optional[str] = None
    best_score: Optional[float] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)
    message: str


class PredictRequest(BaseModel):
    latitude: float = Field(..., ge=41.0, le=43.0)
    longitude: float = Field(..., ge=-88.5, le=-87.0)
    date: Optional[datetime] = None
    hour: Optional[int] = Field(None, ge=0, le=23)
    community_area: Optional[int] = None
    district: Optional[int] = None
    crimes_last_week: Optional[float] = None
    crimes_last_day: Optional[float] = None
    crime_density: Optional[float] = None
    arrest_rate: Optional[float] = None
    domestic_ratio: Optional[float] = None
    violent_ratio: Optional[float] = None


class ExplanationFactor(BaseModel):
    feature: str
    contribution: float
    direction: str
    human_label: str


class PredictResponse(BaseModel):
    grid_id: str
    latitude: float
    longitude: float
    probability: float
    confidence: float
    risk_level: str
    risk_color: str
    is_hotspot: bool
    model_name: str
    explanation: List[ExplanationFactor]
    recommendations: List[str]
    prediction_date: datetime


class ModelInfo(BaseModel):
    name: str
    is_best: bool
    metrics: Dict[str, float]
    best_params: Dict[str, Any] = Field(default_factory=dict)
    training_time_seconds: Optional[float] = None


class ModelsResponse(BaseModel):
    models: List[ModelInfo]
    best_model: Optional[str] = None


class HotspotItem(BaseModel):
    grid_id: str
    latitude: float
    longitude: float
    probability: float
    risk_level: str
    community_area: Optional[int] = None
    district: Optional[int] = None
    crime_count: Optional[int] = None


class HotspotsResponse(BaseModel):
    count: int
    threshold: float
    hotspots: List[HotspotItem]


class CrimeFilter(BaseModel):
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    primary_type: Optional[str] = None
    district: Optional[int] = None
    community_area: Optional[int] = None
    limit: int = Field(100, ge=1, le=5000)


class CrimeItem(BaseModel):
    case_number: Optional[str]
    date: Optional[datetime]
    primary_type: Optional[str]
    description: Optional[str]
    location_description: Optional[str]
    arrest: Optional[bool]
    domestic: Optional[bool]
    beat: Optional[int]
    district: Optional[int]
    ward: Optional[int]
    community_area: Optional[int]
    latitude: Optional[float]
    longitude: Optional[float]
    year: Optional[int]


class CrimesResponse(BaseModel):
    count: int
    crimes: List[CrimeItem]


class StatisticsResponse(BaseModel):
    total_crimes: int
    hotspots: int
    safest_area: Optional[str]
    most_dangerous_area: Optional[str]
    average_daily_crimes: float
    crime_growth: float
    arrest_rate: float
    domestic_crime_pct: float
    top_crime_types: Dict[str, int]
    by_district: Dict[str, int]
    by_hour: Dict[str, int]


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float


class FeatureImportanceResponse(BaseModel):
    model_name: str
    features: List[FeatureImportanceItem]


class ShapRequest(BaseModel):
    latitude: float
    longitude: float
    features: Optional[Dict[str, float]] = None


class ShapResponse(BaseModel):
    base_value: float
    shap_values: Dict[str, float]
    top_factors: List[ExplanationFactor]


class ExportResponse(BaseModel):
    format: str
    path: str
    rows: int
    message: str


class ConfigUpdateRequest(BaseModel):
    grid_size_meters: Optional[int] = None
    hotspot_threshold: Optional[int] = None
    prediction_window_days: Optional[int] = None
    map_style: Optional[str] = None


class MessageResponse(BaseModel):
    message: str
    detail: Optional[Any] = None

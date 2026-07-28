"""CrimeScope AI – Application configuration loader."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


ROOT_DIR = Path(__file__).resolve().parent.parent


class ProjectConfig(BaseModel):
    name: str = "CrimeScope AI"
    version: str = "1.0.0"
    description: str = "Intelligent Crime Hotspot Prediction Platform"


class DataConfig(BaseModel):
    raw_path: str = "data/raw/chicago_crimes.csv"
    processed_path: str = "data/processed"
    sample_rows: Optional[int] = 150000
    download_url: str = "https://data.cityofchicago.org/resource/ijzp-q8t2.csv"
    download_limit: int = 150000
    chicago_center: Dict[str, float] = Field(
        default_factory=lambda: {"lat": 41.8781, "lon": -87.6298}
    )
    bounds: Dict[str, float] = Field(
        default_factory=lambda: {
            "lat_min": 41.64,
            "lat_max": 42.02,
            "lon_min": -87.94,
            "lon_max": -87.52,
        }
    )


class GridConfig(BaseModel):
    size_meters: int = 500
    hotspot_threshold: int = 10
    prediction_window_days: int = 7


class TrainingConfig(BaseModel):
    test_size: float = 0.2
    validation_size: float = 0.1
    random_seed: int = 42
    cv_folds: int = 3
    metric: str = "roc_auc"
    max_training_rows: int = 50000
    hyperparameter_search: str = "randomized"
    n_iter: int = 10
    models: List[str] = Field(
        default_factory=lambda: [
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "gradient_boosting",
            "extra_trees",
            "xgboost",
            "lightgbm",
            "catboost",
        ]
    )


class ModelPathsConfig(BaseModel):
    artifact_dir: str = "models"
    best_model_path: str = "models/best_model.joblib"
    preprocessor_path: str = "models/preprocessor.joblib"
    metrics_path: str = "models/metrics.json"
    feature_names_path: str = "models/feature_names.json"


class DatabaseConfig(BaseModel):
    url: str = "sqlite:///data/crimescope.db"


class ApiConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])
    title: str = "CrimeScope AI API"
    docs_url: str = "/docs"


class FrontendConfig(BaseModel):
    api_base_url: str = "http://localhost:8000"
    map_style: str = "carto-darkmatter"
    default_zoom: int = 11
    theme: str = "dark"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


class FeaturesConfig(BaseModel):
    include_weather: bool = False
    include_demographics: bool = False


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    grid: GridConfig = Field(default_factory=GridConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    model: ModelPathsConfig = Field(default_factory=ModelPathsConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    frontend: FrontendConfig = Field(default_factory=FrontendConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


class EnvSettings(BaseSettings):
    """Environment variable overrides."""

    crimescope_env: str = "development"
    crimescope_api_host: Optional[str] = None
    crimescope_api_port: Optional[int] = None
    crimescope_database_url: Optional[str] = None
    crimescope_log_level: Optional[str] = None
    crimescope_api_base_url: Optional[str] = None
    crimescope_random_seed: Optional[int] = None

    class Config:
        env_file = ".env"
        extra = "ignore"


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@lru_cache()
def get_config(config_path: Optional[str] = None) -> AppConfig:
    """Load and cache application configuration."""
    path = Path(config_path) if config_path else ROOT_DIR / "config.yaml"
    raw = _load_yaml(path)
    cfg = AppConfig(**raw)

    env = EnvSettings()
    if env.crimescope_api_host:
        cfg.api.host = env.crimescope_api_host
    if env.crimescope_api_port:
        cfg.api.port = env.crimescope_api_port
    if env.crimescope_database_url:
        cfg.database.url = env.crimescope_database_url
    if env.crimescope_log_level:
        cfg.logging.level = env.crimescope_log_level
    if env.crimescope_api_base_url:
        cfg.frontend.api_base_url = env.crimescope_api_base_url
    if env.crimescope_random_seed is not None:
        cfg.training.random_seed = env.crimescope_random_seed

    # Absolute paths relative to project root
    for attr in ("raw_path", "processed_path"):
        p = getattr(cfg.data, attr)
        if not os.path.isabs(p):
            setattr(cfg.data, attr, str(ROOT_DIR / p))

    for attr in (
        "artifact_dir",
        "best_model_path",
        "preprocessor_path",
        "metrics_path",
        "feature_names_path",
    ):
        p = getattr(cfg.model, attr)
        if not os.path.isabs(p):
            setattr(cfg.model, attr, str(ROOT_DIR / p))

    if cfg.database.url.startswith("sqlite:///"):
        db_path = cfg.database.url.replace("sqlite:///", "", 1)
        if not os.path.isabs(db_path):
            cfg.database.url = f"sqlite:///{ROOT_DIR / db_path}"

    return cfg


def resolve_path(relative: str) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(relative)
    return p if p.is_absolute() else ROOT_DIR / p

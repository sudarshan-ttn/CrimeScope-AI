"""SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    JSON,
)

from backend.database.session import Base


class CrimeRecord(Base):
    __tablename__ = "crime_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    case_number = Column(String(64), index=True)
    date = Column(DateTime, index=True)
    primary_type = Column(String(128), index=True)
    description = Column(String(512))
    location_description = Column(String(256))
    arrest = Column(Boolean, default=False)
    domestic = Column(Boolean, default=False)
    beat = Column(Integer, index=True)
    district = Column(Integer, index=True)
    ward = Column(Integer, index=True)
    community_area = Column(Integer, index=True)
    latitude = Column(Float)
    longitude = Column(Float)
    year = Column(Integer, index=True)
    updated_on = Column(DateTime)
    grid_id = Column(String(64), index=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    grid_id = Column(String(64), index=True)
    latitude = Column(Float)
    longitude = Column(Float)
    community_area = Column(Integer, nullable=True)
    district = Column(Integer, nullable=True)
    prediction_date = Column(DateTime, index=True)
    probability = Column(Float)
    risk_level = Column(String(32))
    is_hotspot = Column(Boolean)
    explanation = Column(JSON)
    recommendations = Column(JSON)
    model_name = Column(String(128))
    created_at = Column(DateTime, default=datetime.utcnow)


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(128), index=True)
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    roc_auc = Column(Float)
    pr_auc = Column(Float)
    best_params = Column(JSON)
    training_time_seconds = Column(Float)
    is_best = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class TrainingHistory(Base):
    __tablename__ = "training_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), index=True)
    status = Column(String(32))
    n_samples = Column(Integer)
    n_features = Column(Integer)
    best_model = Column(String(128))
    best_score = Column(Float)
    metrics_summary = Column(JSON)
    config_snapshot = Column(JSON)
    started_at = Column(DateTime)
    finished_at = Column(DateTime, nullable=True)
    notes = Column(Text, nullable=True)


class AppConfiguration(Base):
    __tablename__ = "app_configuration"

    id = Column(Integer, primary_key=True, autoincrement=True)
    key = Column(String(128), unique=True, index=True)
    value = Column(JSON)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class UserPreference(Base):
    __tablename__ = "user_preferences"

    id = Column(Integer, primary_key=True, autoincrement=True)
    key = Column(String(128), unique=True, index=True)
    value = Column(JSON)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ProcessedFeature(Base):
    __tablename__ = "processed_features"

    id = Column(Integer, primary_key=True, autoincrement=True)
    grid_id = Column(String(64), index=True)
    week_start = Column(DateTime, index=True)
    features = Column(JSON)
    target = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)

"""API routers."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from backend.config import get_config
from backend.ml.explainer import explain_instance
from backend.ml.predictor import get_predictor
from backend.schemas import (
    ConfigUpdateRequest,
    CrimesResponse,
    ExportResponse,
    FeatureImportanceResponse,
    HealthResponse,
    HotspotsResponse,
    MessageResponse,
    ModelsResponse,
    PredictRequest,
    PredictResponse,
    ShapRequest,
    ShapResponse,
    StatisticsResponse,
    TrainRequest,
    TrainResponse,
)
from backend.services import (
    ConfigService,
    CrimeService,
    ExportService,
    HotspotService,
    ModelService,
    PredictionService,
    StatisticsService,
    TrainingService,
)
from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    cfg = get_config()
    predictor = get_predictor()
    return HealthResponse(
        status="ok",
        version=cfg.project.version,
        timestamp=datetime.utcnow(),
        model_loaded=predictor.is_loaded,
    )


@router.post("/train", response_model=TrainResponse, tags=["Machine Learning"])
def train(request: TrainRequest) -> TrainResponse:
    try:
        result = TrainingService.train(
            grid_size_meters=request.grid_size_meters,
            hotspot_threshold=request.hotspot_threshold,
            max_rows=request.max_rows,
            hyperparameter_search=request.hyperparameter_search,
            models=request.models,
        )
        return TrainResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/predict", response_model=PredictResponse, tags=["Machine Learning"])
def predict(request: PredictRequest) -> PredictResponse:
    payload = request.model_dump()
    result = PredictionService.predict(payload)
    return PredictResponse(
        grid_id=result["grid_id"],
        latitude=result["latitude"],
        longitude=result["longitude"],
        probability=result["probability"],
        confidence=result["confidence"],
        risk_level=result["risk_level"],
        risk_color=result["risk_color"],
        is_hotspot=result["is_hotspot"],
        model_name=result["model_name"],
        explanation=result["explanation"],
        recommendations=result["recommendations"],
        prediction_date=result["prediction_date"]
        if isinstance(result["prediction_date"], datetime)
        else datetime.utcnow(),
    )


@router.get("/models", response_model=ModelsResponse, tags=["Machine Learning"])
def models() -> ModelsResponse:
    data = ModelService.list_models()
    return ModelsResponse(**data)


@router.get("/model-metrics", tags=["Machine Learning"])
def model_metrics():
    return ModelService.get_metrics()


@router.get(
    "/feature-importance",
    response_model=FeatureImportanceResponse,
    tags=["Machine Learning"],
)
def feature_importance() -> FeatureImportanceResponse:
    return FeatureImportanceResponse(**ModelService.feature_importance())


@router.post("/shap", response_model=ShapResponse, tags=["Explainability"])
def shap_explain(request: ShapRequest) -> ShapResponse:
    predictor = get_predictor()
    payload = {
        "latitude": request.latitude,
        "longitude": request.longitude,
        **(request.features or {}),
    }
    result = predictor.predict(payload)
    shap_data = result.get("shap") or {}
    return ShapResponse(
        base_value=shap_data.get("base_value", 0.0),
        shap_values=shap_data.get("shap_values", {}),
        top_factors=shap_data.get("top_factors", result["explanation"]),
    )


@router.get("/hotspots", response_model=HotspotsResponse, tags=["Analytics"])
def hotspots(
    threshold: Optional[float] = Query(None, ge=0, le=1),
    limit: int = Query(100, ge=1, le=1000),
) -> HotspotsResponse:
    return HotspotsResponse(**HotspotService.list_hotspots(threshold=threshold, limit=limit))


@router.get("/crimes", response_model=CrimesResponse, tags=["Analytics"])
def crimes(
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    primary_type: Optional[str] = None,
    district: Optional[int] = None,
    community_area: Optional[int] = None,
    limit: int = Query(100, ge=1, le=5000),
) -> CrimesResponse:
    return CrimesResponse(
        **CrimeService.list_crimes(
            start_date=start_date,
            end_date=end_date,
            primary_type=primary_type,
            district=district,
            community_area=community_area,
            limit=limit,
        )
    )


@router.get("/statistics", response_model=StatisticsResponse, tags=["Analytics"])
def statistics() -> StatisticsResponse:
    return StatisticsResponse(**StatisticsService.compute())


@router.get("/export", response_model=ExportResponse, tags=["Data"])
def export(fmt: str = Query("csv", pattern="^(csv|json)$")) -> ExportResponse:
    return ExportResponse(**ExportService.export_predictions(fmt=fmt))


@router.get("/config", tags=["System"])
def get_config_endpoint():
    return ConfigService.get()


@router.put("/config", response_model=MessageResponse, tags=["System"])
def update_config(request: ConfigUpdateRequest) -> MessageResponse:
    updated = ConfigService.update(request.model_dump(exclude_none=True))
    return MessageResponse(message="Configuration updated", detail=updated)

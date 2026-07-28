"""Database tests."""

from __future__ import annotations

from datetime import datetime

from backend.database.models import PredictionRecord, TrainingHistory
from backend.database.session import init_db, session_scope


def test_init_and_insert():
    init_db()
    with session_scope() as session:
        session.add(
            PredictionRecord(
                grid_id="G_1_1",
                latitude=41.88,
                longitude=-87.63,
                prediction_date=datetime.utcnow(),
                probability=0.77,
                risk_level="High",
                is_hotspot=True,
                explanation=[{"feature": "crimes_last_week", "contribution": 0.2}],
                recommendations=["Increase patrols"],
                model_name="test",
            )
        )
        session.add(
            TrainingHistory(
                run_id="test123",
                status="completed",
                n_samples=100,
                n_features=10,
                best_model="random_forest",
                best_score=0.9,
                metrics_summary={},
                config_snapshot={},
                started_at=datetime.utcnow(),
                finished_at=datetime.utcnow(),
            )
        )

    with session_scope() as session:
        n = session.query(PredictionRecord).filter_by(grid_id="G_1_1").count()
        assert n >= 1
        h = session.query(TrainingHistory).filter_by(run_id="test123").first()
        assert h is not None
        assert h.best_model == "random_forest"

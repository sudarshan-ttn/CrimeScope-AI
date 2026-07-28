# CrimeScope AI – Intelligent Crime Hotspot Prediction Platform

<p align="center">
  <b>Classical Machine Learning · Geospatial Analytics · Explainable AI</b><br/>
  Predict whether Chicago grid cells will become crime hotspots — with SHAP explanations, rich dashboards, and a production-style FastAPI backend.
</p>

---

## Overview

**CrimeScope AI** is an end-to-end classical ML application (not a notebook demo) that answers:

- Which locations are most likely to become crime hotspots tomorrow?
- Which areas are becoming more dangerous over time?
- What factors contribute most to hotspot formation?
- Which crime types dominate each neighbourhood?

Crimes are aggregated into configurable geographic grids (default **500 m × 500 m**). A grid-week is labelled a **hotspot** when crime counts exceed a configurable threshold (default **10 / week**). Multiple classical models are trained and compared; the best model (by ROC-AUC) is persisted and used for live prediction with **SHAP** explanations and rule-based police recommendations.

---

## Architecture

```
┌─────────────────┐     REST      ┌──────────────────────────────┐
│  Streamlit UI   │◄─────────────►│  FastAPI (Swagger /docs)     │
│  Plotly/Folium  │               │  Services · Schemas · ORM    │
└─────────────────┘               └──────────────┬───────────────┘
                                                 │
                      ┌──────────────────────────┼──────────────────┐
                      ▼                          ▼                  ▼
               ┌─────────────┐          ┌────────────────┐   ┌──────────┐
               │ ML Pipeline │          │ SQLite         │   │ Artifacts│
               │ Clean→FE→   │          │ crimes, preds, │   │ joblib + │
               │ Train→SHAP  │          │ metrics, cfg   │   │ metrics  │
               └─────────────┘          └────────────────┘   └──────────┘
```

---

## Folder Structure

```
CrimeScope-AI/
├── backend/           # FastAPI app, ML pipeline, DB, services
│   ├── api/           # REST routes
│   ├── database/      # SQLAlchemy models & session
│   ├── ml/            # Cleaning, features, training, SHAP, predict
│   ├── schemas/       # Pydantic models
│   ├── services/      # Business logic
│   └── utils/         # Geo, logging, helpers
├── frontend/          # Streamlit dashboard
│   ├── pages/         # Multi-page navigation
│   ├── components/    # Charts, maps, UI kit
│   └── assets/        # Custom CSS
├── scripts/           # Download / sample / train / predict CLIs
├── notebooks/         # Professional EDA notebook
├── data/raw|processed
├── models/            # Trained artifacts
├── reports/screenshots
├── tests/
├── config.yaml
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

---

## Tech Stack

| Layer | Tools |
|-------|--------|
| Backend | Python 3.12, FastAPI, SQLAlchemy, SQLite, Pydantic |
| ML | Pandas, NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, Joblib |
| Viz | Plotly, Folium, PyDeck, Matplotlib |
| Frontend | Streamlit + custom CSS (dark glassmorphism) |
| Ops | Docker, Makefile, pytest |

---

## Quick Start

### 1. Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

> **macOS note:** XGBoost / LightGBM need OpenMP. Install with `brew install libomp` if those models fail to import. CatBoost and scikit-learn models still train without it.

### 2. Prepare data

**Option A – synthetic demo (recommended for class demos):**

```bash
make generate-sample
# or: python scripts/generate_sample_data.py --n 25000
```

**Option B – official Chicago open data:**

```bash
make download-data
# or: python scripts/download_data.py --limit 150000
```

### 3. Train models

```bash
make train
# or: python scripts/train_models.py --search randomized
```

Trains Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, Extra Trees, XGBoost, LightGBM, and CatBoost; selects the best by ROC-AUC; writes artifacts to `models/`.

### 4. Run the stack

```bash
# Terminal 1 – API (Swagger at http://localhost:8000/docs)
make api

# Terminal 2 – Dashboard (http://localhost:8501)
make frontend
```

### Docker

```bash
make docker-up
# API  → http://localhost:8000/docs
# UI   → http://localhost:8501
```

---

## Machine Learning Pipeline

1. **Cleaning** – dedupe, parse dates, drop invalid coordinates, standardise categories  
2. **Feature engineering** – time, spatial, historical, crime-type, arrest/domestic ratios  
3. **Hotspot labels** – grid × week counts vs threshold  
4. **Training** – 8 classical models + Grid/RandomizedSearchCV  
5. **Evaluation** – Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix, learning/calibration curves, permutation importance  
6. **Explainability** – SHAP summary + per-prediction top factors  
7. **Recommendations** – rule-based patrol / CCTV / lighting actions by risk tier  

### Target definition

| Setting | Default |
|---------|---------|
| Grid size | 500 m |
| Threshold | 10 crimes / week |
| Label | `hotspot = 1` if *next week* count ≥ threshold |

Tune via `config.yaml` or the **Settings** page.

---

## REST API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service health + model status |
| POST | `/train` | Trigger training pipeline |
| POST | `/predict` | Hotspot probability + SHAP + recommendations |
| GET | `/models` | Model leaderboard |
| GET | `/model-metrics` | Full metrics JSON |
| GET | `/feature-importance` | Best-model importances |
| POST | `/shap` | SHAP explanation for a point |
| GET | `/hotspots` | Current predicted hotspots |
| GET | `/crimes` | Filtered crime records |
| GET | `/statistics` | KPI aggregates |
| GET | `/export` | Export predictions CSV/JSON |
| GET/PUT | `/config` | Runtime configuration |

Interactive docs: **http://localhost:8000/docs**

### Example prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"latitude":41.8781,"longitude":-87.6298,"crimes_last_week":14,"violent_ratio":0.3}'
```

---

## Dashboard Pages

| Page | Purpose |
|------|---------|
| Home | Animated hero, KPI cards, module navigation |
| Prediction | Location scoring, risk colours, SHAP factors, actions |
| Hotspot Explorer | Heatmap, clusters, hexbin, grid overlay |
| Historical Analysis | Area growth & neighbourhood crime dominance |
| Crime Trends | Temporal + category analytics (sunburst, treemap, Pareto…) |
| Model Performance | Leaderboard, ROC/PR, confusion matrix, SHAP global |
| EDA | Missingness, distributions, correlation, outliers |
| Settings | Grid / threshold / train trigger |
| About | Project story & stack |

---

## Screenshots

Add captures under `reports/screenshots/`:

| File | Description |
|------|-------------|
| `landing_hero.png` | Home hero + KPIs |
| `prediction_panel.png` | Prediction + explanation |
| `hotspot_map.png` | Hotspot explorer map |
| `model_leaderboard.png` | Model comparison |
| `crime_trends.png` | Trends analytics |

---

## Testing

```bash
make test
# or: pytest tests/ -v
```

Covers cleaning/geo helpers, ML feature+train smoke tests, FastAPI endpoints, and SQLite persistence.

---

## Configuration

See [`config.yaml`](config.yaml) for:

- Grid size & hotspot threshold  
- Train/test split, CV folds, selection metric  
- Model list & hyperparameter search mode  
- Map style, API host, database URL  

Environment overrides via `.env` (see `.env.example`).

---

## Dataset Notes

- Source: [Chicago Crimes – 2001 to Present](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2)  
- Required fields: Case Number, Date, Primary Type, Description, Location Description, Arrest, Domestic, Beat, District, Ward, Community Area, Latitude, Longitude, Year, Updated On  
- Missing values are handled in the cleaning stage; out-of-bounds coordinates are dropped  

---

## Future Enhancements

- Live weather / census demographic joins  
- Streaming ingestion + scheduled re-training  
- Multi-city support  
- Auth-gated API + role-based dashboard  
- Alerting when predicted hotspot probability spikes  

---

## Disclaimer

Built for **ML coursework and portfolio demonstration**. Not an operational law-enforcement system. Predictions reflect historical statistical patterns and must not be used as sole grounds for policing decisions.

---

## License

Educational / demonstration use. Chicago crime data © City of Chicago (open data terms apply).

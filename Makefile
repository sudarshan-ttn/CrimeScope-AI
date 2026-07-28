.PHONY: help install download-data generate-sample train api frontend test docker-build docker-up docker-down clean lint

export PYTHONPATH := $(CURDIR):$(PYTHONPATH)

help:
	@echo "CrimeScope AI – Available commands"
	@echo "  make install          Install Python dependencies"
	@echo "  make download-data    Download Chicago Crime dataset"
	@echo "  make generate-sample  Generate synthetic demo dataset"
	@echo "  make train            Train ML models"
	@echo "  make api              Start FastAPI backend"
	@echo "  make frontend         Start Streamlit frontend"
	@echo "  make test             Run test suite"
	@echo "  make docker-build     Build Docker images"
	@echo "  make docker-up        Start full stack with Docker Compose"
	@echo "  make docker-down      Stop Docker Compose stack"
	@echo "  make clean            Remove caches and temp files"

install:
	pip install -r requirements.txt

download-data:
	python scripts/download_data.py

generate-sample:
	python scripts/generate_sample_data.py

train:
	python scripts/train_models.py

predict:
	python scripts/predict.py

api:
	uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

frontend:
	streamlit run frontend/app.py --server.port 8501

test:
	pytest tests/ -v --tb=short

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "Cleaned caches."

# ==============================================================================
# Confidential NER - Makefile
# ==============================================================================
# Single entry point for all operations
# Usage: make <target>

SHELL := /bin/bash
PYTHON := uv run python
PACKAGE := src

# ─── Setup ───────────────────────────────────────────────────────────────────

.PHONY: install install-dev install-all

install:
	uv sync

install-dev:
	uv sync --extra dev

install-all:
	uv sync --all-extras

# ─── Code Quality ───────────────────────────────────────────────────────────

.PHONY: lint format typecheck test

lint:
	ruff check $(PACKAGE)/

format:
	ruff format $(PACKAGE)/

typecheck:
	mypy $(PACKAGE)/

test:
	pytest tests/ -v --cov=$(PACKAGE) --cov-report=term-missing

# ─── Data Generation ────────────────────────────────────────────────────────

.PHONY: generate-data validate-data

generate-data:
	$(PYTHON) main.py generate-data

generate-data-small:
	$(PYTHON) main.py generate-data --volume 100000

validate-data:
	$(PYTHON) main.py validate-data

# ─── Training ───────────────────────────────────────────────────────────────

.PHONY: train train-all train-ensemble

train:
	$(PYTHON) main.py train $(ARGS)

train-all:
	$(PYTHON) main.py train --all

train-ensemble:
	$(PYTHON) main.py train --ensemble

# ─── Evaluation ─────────────────────────────────────────────────────────────

.PHONY: evaluate evaluate-report

evaluate:
	$(PYTHON) main.py evaluate

evaluate-report:
	$(PYTHON) main.py evaluate --report report.json

# ─── Inference & Export ─────────────────────────────────────────────────────

.PHONY: predict export-onnx serve

predict:
	$(PYTHON) main.py predict $(ARGS)

export-onnx:
	$(PYTHON) main.py export-onnx

serve:
	$(PYTHON) main.py serve

# ─── MLOps ───────────────────────────────────────────────────────────────────

.PHONY: experiment mlflow-register deploy-staging deploy-prod monitor active-learn

experiment:
	$(PYTHON) main.py experiment start

mlflow-register:
	$(PYTHON) main.py experiment register --model-path $(MODEL_PATH) --model-name $(MODEL_NAME)

deploy-staging:
	$(PYTHON) main.py deploy --environment staging

deploy-prod:
	$(PYTHON) main.py deploy --environment production

monitor:
	$(PYTHON) main.py monitor drift

active-learn:
	$(PYTHON) main.py active-learn $(ARGS)

# ─── DVC ─────────────────────────────────────────────────────────────────────

.PHONY: dvc-pull dvc-push dvc-repro

dvc-pull:
	dvc pull

dvc-push:
	dvc push

dvc-repro:
	dvc repro

# ─── Docker ─────────────────────────────────────────────────────────────────

.PHONY: docker-build docker-build-train docker-build-serve

docker-build-train:
	docker build -f docker/Dockerfile.train -t ner-train:latest .

docker-build-serve:
	docker build -f docker/Dockerfile.serve -t ner-serve:latest .

docker-build-tokenizer:
	docker build -f docker/Dockerfile.tokenizer -t ner-tokenizer:latest .

# ─── Infrastructure ─────────────────────────────────────────────────────────

.PHONY: terraform-apply terraform-plan

terraform-apply:
	cd terraform && terraform apply

terraform-plan:
	cd terraform && terraform plan

# ─── Cleanup ────────────────────────────────────────────────────────────────

.PHONY: clean clean-data clean-models clean-all

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache .mypy_cache

clean-data:
	rm -rf data/synthetic/*.parquet

clean-models:
	rm -rf models/checkpoints/*

clean-all: clean clean-data clean-models

# ─── Help ────────────────────────────────────────────────────────────────────

.PHONY: help

help:
	@echo "Confidential NER - Makefile"
	@echo ""
	@echo "Setup:"
	@echo "  make install           Install production dependencies"
	@echo "  make install-dev       Install dev dependencies"
	@echo "  make install-all       Install all dependencies"
	@echo ""
	@echo "Code Quality:"
	@echo "  make lint              Run ruff linter"
	@echo "  make format            Run ruff formatter"
	@echo "  make typecheck         Run mypy type checker"
	@echo "  make test              Run pytest"
	@echo ""
	@echo "Data:"
	@echo "  make generate-data     Generate full 5M synthetic dataset"
	@echo "  make validate-data     Run Great Expectations validation"
	@echo ""
	@echo "Training:"
	@echo "  make train ARGS=...    Train a single model"
	@echo "  make train-all         Train all 4 models"
	@echo "  make train-ensemble    Train ensemble voter"
	@echo ""
	@echo "Evaluation:"
	@echo "  make evaluate          Run evaluation"
	@echo ""
	@echo "Inference:"
	@echo "  make predict ARGS=...  Run inference"
	@echo "  make export-onnx       Export to ONNX"
	@echo "  make serve             Start FastAPI server"
	@echo ""
	@echo "MLOps:"
	@echo "  make experiment        Start MLflow experiment"
	@echo "  make deploy-staging    Deploy to staging"
	@echo "  make deploy-prod       Deploy to production"
	@echo "  make monitor           Generate drift reports"
	@echo "  make active-learn      Trigger active learning round"
	@echo ""
	@echo "Infrastructure:"
	@echo "  make docker-build      Build Docker images"
	@echo "  make terraform-apply   Apply Terraform"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean             Clean cache files"
	@echo "  make clean-all         Full cleanup"

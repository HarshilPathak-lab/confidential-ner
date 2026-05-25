# Confidential NER

Named Entity Recognition pipeline for identifying **confidential data elements** (PII/PHI/sensitive data) within text, covering 66 specific entity types across 8 categories. Designed for global regulatory compliance (GDPR, HIPAA, CCPA, PIPEDA, DPDP India, LGPD Brazil, APPs Australia).

---

## Table of Contents

- [Overview](#overview)
- [Entity Taxonomy](#entity-taxonomy)
- [Technology Stack](#technology-stack)
- [Architecture](#architecture)
- [Setup](#setup)
- [CLI Reference](#cli-reference)
- [MLOps Workflow](#mlops-workflow)
- [Project Structure](#project-structure)
- [Implementation Phases](#implementation-phases)
- [Configuration Reference](#configuration-reference)
- [Development](#development)

---

## Overview

### Problem

Organizations handle vast amounts of text containing confidential data — government IDs, financial information, medical records, digital identifiers, and demographic sensitive data. Manually identifying and redacting these elements is error-prone and unsustainable at scale.

### Solution

An ensemble of fine-tuned transformer models (DistilBERT, BERT-base, RoBERTa-base, XLM-RoBERTa) that jointly predict 66 types of confidential data entities using a flat BIO tagging scheme (133 labels total). The pipeline includes:

- **Synthetic data generation** at scale (5M samples) using Faker with multi-locale providers and contextual templates
- **MLflow experiment tracking & model registry** for full lifecycle governance
- **DVC data versioning** for reproducible datasets
- **Great Expectations** quality gates before every training run
- **Prefect orchestration** for end-to-end pipeline automation
- **KServe** deployment with ONNX Runtime for production inference
- **Evidently & NannyML** monitoring for data/concept drift
- **LabelStudio** active learning loop for continuous improvement

### Label Scheme

Flat **IOB2 (BIO)** tagging: `B-ENTITY`, `I-ENTITY`, `O` (outside).

- 66 entity types × 2 (B, I) = 132 entity labels + 1 O tag = **133 total labels**

---

## Entity Taxonomy

### Category 1: PERSONAL_IDENTITY (6 entities)

| Entity | Description | Example |
|---|---|---|
| `FIRST_NAME` | Given or first name | John |
| `LAST_NAME` | Family name or surname | Smith |
| `FULL_NAME` | Complete full name | John Michael Smith |
| `DATE_OF_BIRTH` | Full date of birth | 05/18/1986 |
| `PLACE_OF_BIRTH` | City or country of birth | New York |
| `AGE` | Age or age range | 38 |

### Category 2: CONTACT_INFO (8 entities)

| Entity | Description | Example |
|---|---|---|
| `EMAIL` | Email address | john.smith@example.com |
| `PHONE_NUMBER` | Phone (mobile/landline/fax) | (555) 123-4567 |
| `STREET_ADDRESS` | Full street address | 123 Main St |
| `CITY` | City name | San Francisco |
| `STATE` | State, province, region | CA |
| `ZIP_CODE` | Postal or ZIP code | 94102 |
| `COUNTRY` | Country name | United States |
| `SOCIAL_MEDIA_HANDLE` | Social media username | @johnsmith |

### Category 3: GOVERNMENT_IDS (11 entities)

| Entity | Description | Jurisdiction |
|---|---|---|
| `SSN` | Social Security Number | US |
| `AADHAAR` | Aadhaar number | India |
| `PAN` | Permanent Account Number | India |
| `VOTER_ID` | Voter identification | India, global |
| `PASSPORT` | Passport number | Global |
| `DRIVERS_LICENSE` | Driver's license number | Global |
| `NATIONAL_ID` | National ID card number | EU, Brazil, etc. |
| `TAX_ID` | Tax ID (TIN, TFN, NI number) | Global |
| `ALIEN_REGISTRATION` | Alien registration / I-94 | US |
| `PROFESSIONAL_LICENSE` | Professional license number | Global |
| `SOCIAL_WELFARE_ID` | Social welfare / benefit ID | Global |

### Category 4: FINANCIAL_INFO (9 entities)

| Entity | Description |
|---|---|
| `CREDIT_CARD` | Credit card number |
| `DEBIT_CARD` | Debit card number |
| `BANK_ACCOUNT` | Bank account number |
| `CVV` | Card security code |
| `PIN_CODE` | Numeric personal identification number |
| `INCOME` | Salary or income amount |
| `CREDIT_SCORE` | Credit rating or score |
| `INSURANCE_POLICY` | Insurance policy number |
| `LOAN_RECORDS` | Loan or mortgage record details |

### Category 5: MEDICAL_HEALTH (13 entities)

| Entity | Description |
|---|---|
| `DISEASE` | Diagnosis, disease, medical condition |
| `MEDICATION` | Drug name, dosage, prescription |
| `MEDICAL_RECORD_ID` | Medical record number (MRN) |
| `HEALTH_INSURANCE_ID` | Health insurance beneficiary ID |
| `DATE_OF_ADMISSION` | Hospital admission date |
| `DATE_OF_DISCHARGE` | Hospital discharge date |
| `TEST_RESULTS` | Lab, pathology, imaging results |
| `BLOOD_TYPE` | Blood type (A/B/AB/O + Rh) |
| `GENETIC_DATA` | DNA/RNA sequence information |
| `VACCINATION_STATUS` | Vaccination / immunization records |
| `DISABILITY_INFO` | Disability details |
| `MENTAL_HEALTH` | Mental health / psychological records |
| `MEDICAL_DEVICE_ID` | Medical device serial number |

### Category 6: DIGITAL_IDENTIFIERS (9 entities)

| Entity | Description |
|---|---|
| `IP_ADDRESS` | IPv4 or IPv6 address |
| `MAC_ADDRESS` | Media Access Control address |
| `IMEI` | International Mobile Equipment Identity |
| `SUBNET_MASK` | Network subnet mask |
| `DEVICE_ID` | Device unique identifier / UDID |
| `BROWSER_FINGERPRINT` | Browser / device fingerprint |
| `COOKIE_ID` | HTTP cookie / tracker ID |
| `ADVERTISING_ID` | IDFA (iOS), AAID (Android), GAID |
| `ICCID` | SIM card identifier |

### Category 7: DEMOGRAPHIC_SENSITIVE (7 entities)

| Entity | Description |
|---|---|
| `GENDER` | Gender identity |
| `SEXUAL_ORIENTATION` | Sexual orientation |
| `MARITAL_STATUS` | Marital status |
| `RACE_ETHNICITY` | Racial or ethnic origin |
| `RELIGION` | Religious beliefs |
| `POLITICAL_OPINION` | Political views / affiliation |
| `CRIMINAL_RECORD` | Criminal history |

### Category 8: VEHICLE_INFO (3 entities)

| Entity | Description |
|---|---|
| `VEHICLE_REGISTRATION` | Vehicle registration number |
| `LICENSE_PLATE` | License plate number |
| `VIN` | Vehicle Identification Number |

---

## Technology Stack

### Core ML/DL

| Component | Library | Purpose |
|---|---|---|
| Deep Learning | PyTorch ≥2.0 | Training, autograd, CUDA/DDP, mixed precision |
| NLP Models | HuggingFace Transformers ≥4.30 | Pre-trained models + tokenizers |
| Data Loading | HuggingFace Datasets ≥2.10 | Memory-mapped Parquet, sharding |
| Tokenization | HuggingFace Tokenizers ≥0.14 | Fast WordPiece/BPE with alignment |
| Evaluation | seqeval ≥1.2 | NER-specific P/R/F1 metrics |

### Data

| Component | Library | Purpose |
|---|---|---|
| Processing | NumPy, Pandas, PyArrow | Array ops, columnar storage |
| Synthetic Data | Faker ≥18.0 | Multi-locale PII generation |
| Augmentation | nlpaug ≥1.1 | Synonym, back-translation, noise |

### MLOps

| Component | Library | Purpose |
|---|---|---|
| Experiment Tracking | MLflow ≥2.6 | Self-hosted, PostgreSQL + MinIO |
| Data Versioning | DVC ≥3.0 + MinIO | Parquet shard versioning |
| Data Quality | Great Expectations ≥0.18 | Pre-training validation suites |
| Orchestration | Prefect ≥2.10 | End-to-end pipeline automation |
| Model Serving | KServe ≥0.11 + ONNX Runtime | Production inference on K8s |
| Monitoring | Evidently + NannyML | Data drift + concept drift |
| Active Learning | LabelStudio ≥1.11 | Human-in-the-loop annotation |
| CI/CD | GitLab CI (self-hosted) | Code, data, training pipelines |

### Infrastructure

| Component | Tool |
|---|---|
| Containerization | Docker |
| Orchestration | Kubernetes ≥1.28 |
| IaC | Terraform ≥1.5 |
| Package Mgmt | Helm ≥3.12 |
| Object Store | MinIO (self-hosted S3) |
| Database | PostgreSQL ≥15 |

---

## Architecture

```
                    ┌────────────────────────────────────────────┐
                    │              GITLAB CI (Self-Hosted)        │
                    │  Code CI │ Data CI │ Training CI │ Deploy  │
                    └──────────────────┬─────────────────────────┘
                                       │ triggers
                                       ▼
                    ┌────────────────────────────────────────────┐
                    │          PRECEFI SERVER (Self-Hosted)        │
                    │  Flow: Gen > Validate > Train > Eval > Reg │
                    └──────┬──────────────┬──────────────┬───────┘
                           │              │              │
                    ┌──────▼──────┐ ┌─────▼──────┐ ┌─────▼──────┐
                    │   DVC +     │ │ GREAT      │ │   MLFLOW   │
                    │ MinIO (S3)  │ │ EXPECT.    │ │ + Registry │
                    │ Data Vers.  │ │ Data Qual. │ │ Experiment │
                    └─────────────┘ └────────────┘ └──────┬──────┘
                                                          │
                    ┌─────────────────────────────────────▼─────────┐
                    │           TRAINING PIPELINE                    │
                    │  +----------+ +----------+ +--------------+   │
                    │  |DistilBERT| |BERT-base | |RoBERTa-base  |   │
                    │  | (small)  | | (base)   | | (base)       |   │
                    │  +----+-----+ +----+-----+ +------+-------+   │
                    │       +----------+----------+                  │
                    │                  |                             │
                    │         +------------------+                   │
                    │         |  ENSEMBLE VOTER  |  (soft voting)    │
                    │         +------------------+                   │
                    +────────────────────────────────────────────────+
                                       |
                    +------------------+------------------+
                    |                                     |
                    v                                     v
    +----------------------------+    +----------------------------+
    |      KSERVE ON K8S         |    |   ACTIVE LEARNING LOOP     |
    |  Transformer (Tokenizer)   |    |   Uncertainty Sampling     |
    |  Predictor (ONNX Runtime)  |    |   +> LabelStudio            |
    |  +> Canary deployments     |    |   +> Human annotate         |
    |  +> HPA auto-scaling       |    |   +> Fine-tune + redeploy   |
    +------------+---------------+    +----------------------------+
                 |
    +------------+---------------+
    |    MONITORING              |
    |  Evidently (data drift)    |
    |  NannyML (concept drift)   |
    |  Custom NER monitors       |
    +----------------------------+
```

### Data Flow

1. **Faker** generates realistic PII values per entity (66 types across 5 locales)
2. **Template engine** slots values into contextual sentences (3 complexity levels)
3. **Document generator** creates multi-sentence documents (emails, forms, medical records, financial statements, API logs)
4. **Augmenter** applies synonym replacement, back-translation, entity permutation, noise injection
5. **BIO labeler** aligns character-level spans to token-level BIO labels (133-label space)
6. **Great Expectations** validates schema, entity balance, no overlapping spans
7. **DVC** versions Parquet shards to MinIO
8. **Prefect** triggers training: 4 models in parallel, then ensemble voter training
9. **MLflow** logs all runs; best model registered in Model Registry
10. **ONNX export** + quantization, deployed to KServe
11. **Evidently + NannyML** monitor production drift
12. **Active learning** samples uncertain predictions, pushed to LabelStudio, human annotated, fine-tuned

---

## Setup

### Prerequisites

- Python ≥3.10
- Docker ≥24.0
- Kubernetes cluster ≥1.28 (for production deployment)
- GPU with CUDA ≥11.8 (for training)

### Quick Start (Local Development)

```bash
# 1. Clone and install
git clone <repo-url> confidential-ner
cd confidential-ner
uv sync --all-extras
source .venv/bin/activate  # (optional, as uv run handles this implicitly)

# 2. Generate data (small sample)
make generate-data-small

# 3. Validate data quality
make validate-data

# 4. Train a model
uv run main.py train --model distilbert-base-uncased

# 5. Evaluate
make evaluate

# 6. Run inference
uv run main.py predict --text "My SSN is 123-45-6789 and email is john@example.com"
```

### Production Setup

See the [Terraform](terraform/) directory for infrastructure provisioning and the [docker](docker/) directory for container build files.

```bash
# Build Docker images
make docker-build-train
make docker-build-serve
make docker-build-tokenizer

# Deploy infrastructure
make terraform-apply

# Deploy model
make deploy-staging
```

---

## CLI Reference

### Data Generation

```bash
# Full 5M sample generation
python main.py generate-data

# Custom volume
python main.py generate-data --volume 100000

# Specific locales
python main.py generate-data --locales en_US en_IN

# Validate generated data
python main.py validate-data
```

### Training

```bash
# Train a single model
python main.py train --model bert-base-uncased
python main.py train --model distilbert-base-uncased
python main.py train --model roberta-base
python main.py train --model xlm-roberta-base

# Train all 4 models
python main.py train --all

# Train ensemble voter weights
python main.py train --ensemble

# Multi-GPU training
torchrun --nproc_per_node=4 python main.py train --model bert-base-uncased
```

### Evaluation

```bash
# Full evaluation on test set
python main.py evaluate

# Evaluate specific entity type
python main.py evaluate --entity DISEASE

# Export JSON report
python main.py evaluate --report results.json
```

### Inference

```bash
# Single text
python main.py predict --text "My SSN is 123-45-6789"

# Batch file
python main.py predict --input data/sample.txt

# Use ensemble
python main.py predict --text "..." --ensemble
```

### Export & Serving

```bash
# Export to ONNX
python main.py export-onnx

# Export with dynamic quantization
python main.py export-onnx --quantize dynamic

# Start FastAPI dev server
python main.py serve

# Deploy to staging/production
python main.py deploy --environment staging
```

### Active Learning

```bash
# Run active learning round
python main.py active-learn --input data/unlabeled.txt

# Specify strategy and budget
python main.py active-learn --strategy entropy --budget 1000
```

### Monitoring

```bash
# Check data drift
python main.py monitor drift

# Check data quality
python main.py monitor quality

# Full monitoring check
python main.py monitor all
```

### MLflow

```bash
# Start experiment run
python main.py experiment start

# Register model in registry
python main.py experiment register --model-path ./models/checkpoints --model-name ner-bert-base
```

### Makefile Targets

```bash
make install              # Install dependencies
make lint                 # Run ruff linter
make typecheck            # Run mypy type checker
make test                 # Run pytest
make generate-data        # Generate full dataset
make train-all            # Train all models
make evaluate             # Full evaluation
make export-onnx          # Export to ONNX
make serve                # Start API server
make deploy-staging       # Deploy to staging
make monitor              # Generate drift reports
make active-learn         # Trigger active learning
```

---

## MLOps Workflow

### 1. Experiment Tracking (MLflow)

Every training run is logged to MLflow with:

- **Parameters**: model type, learning rate, batch size, epochs, warmup ratio, weight decay
- **Metrics**: per-entity precision/recall/F1, micro/macro averages, loss curves
- **Artifacts**: model checkpoints, ONNX exports, tokenizer files
- **Tags**: DVC data version hash, Git commit SHA, environment, training stage

**Model Registry** stages:
1. `None` → Initial training
2. `Staging` → After validation pass
3. `Production` → After approval + canary deployment
4. `Archived` → Deprecated

### 2. Data Versioning (DVC + MinIO)

```bash
dvc init                    # Initialize DVC
dvc remote add minio s3://ner-data   # Remote storage
dvc add data/synthetic      # Track dataset
dvc push                    # Push to MinIO
git tag v1-data-20240518    # Tag dataset version
```

Each MLflow run logs the DVC hash:
```python
mlflow.set_tag("dvc_data_version", dvc_hash)
mlflow.set_tag("dvc_pipeline_stage", "train")
```

### 3. Data Quality (Great Expectations)

Expectation suite validates before every training run:

- All entity type labels in defined set
- BIO tag consistency (no I-ENTITY without B-ENTITY)
- No overlapping spans within same document
- Max sequence length ≤ 512 tokens
- Entity frequency ≥ minimum threshold
- Token-label alignment valid for chosen tokenizer

### 4. Pipeline Orchestration (Prefect)

```python
@flow(name="ner-training-pipeline")
def training_flow(config):
    data = generate_data(config)
    validate_with_gx(data)
    for model in config.models:
        train_model(model, data)
        evaluate_model(model)
    train_ensemble()
    register_in_mlflow()
    export_to_onnx()
    deploy_to_kserve(stage="staging")
```

### 5. Model Serving (KServe + ONNX)

KServe `InferenceService` with two containers:

- **Transformer**: HuggingFace tokenizer (pre-processing)
- **Predictor**: ONNX Runtime (inference)

Ensemble served as 4 ONNX models behind a lightweight router that implements soft-voting aggregation.

### 6. Monitoring (Evidently + NannyML)

| Monitor | Tool | Metric |
|---|---|---|
| Data drift | Evidently | Input distribution shift (KS test, chi-square) |
| Concept drift | NannyML CBPE | Confidence-based F1 estimation |
| Entity frequency | Custom | Per-type frequency shift |
| New entity emergence | Custom | Unknown entity type detection |

### 7. Active Learning (LabelStudio)

1. Deploy model → collect production predictions
2. Sample uncertain predictions (entropy / margin / MC dropout)
3. Push top-K to LabelStudio project
4. Human annotators label
5. Accumulate → trigger fine-tune at threshold (1000+ labels)
6. Deploy updated model → repeat

### 8. CI/CD (GitLab CI)

| Pipeline | Trigger | Steps |
|---|---|---|
| Code CI | Push to any branch | lint → typecheck → test |
| Data CI | Data version update | GX validate → dvc repro |
| Training CI | Manual / schedule | train → eval → register |
| Deploy CI | Registry approval | export ONNX → KServe apply → canary |

---

## Project Structure

```
confidential-ner/
│
+-- .gitlab-ci.yml                  # GitLab CI/CD pipelines
+-- Makefile                        # Single entrypoint for all operations
+-- dvc.yaml                        # DVC pipeline definition
+-- pyproject.toml                  # Project metadata + tool configs
+-- requirements.txt                # Pinned dependencies
+-- README.md                       # This file
+-- main.py                         # CLI entry point
│
+-- configs/                        # YAML configuration files
|   +-- entities.yaml               # 66 entity definitions + patterns
|   +-- data_generation.yaml        # 5M generation parameters
|   +-- model.yaml                  # Architecture per model type
|   +-- training.yaml               # Hyperparameters
|   +-- active_learning.yaml        # Sampling strategy config
|   +-- monitoring.yaml             # Drift detection config
|   +-- serving.yaml                # KServe + ONNX config
│
+-- src/                            # Source code
|   +-- data/                       # Data layer
|   |   +-- taxonomy.py             # Entity definitions, label maps
|   |   +-- dataset.py              # PyTorch Dataset + collator
|   |   +-- generators/             # Synthetic data generators
|   |   |   +-- base.py             # Abstract generator
|   |   |   +-- faker_generator.py  # Faker-based value generation
|   |   |   +-- template_generator.py  # Sentence templates
|   |   |   +-- document_generator.py  # Multi-sentence documents
|   |   |   +-- augmenter.py        # NLP augmentation
|   |   +-- labelers/               # Labeling utilities
|   |   |   +-- bio_labeler.py      # Span -> BIO alignment
|   |   +-- validation/             # Data validation
|   |       +-- suites.py           # Great Expectations suites
|   |
|   +-- models/                     # Model definitions
|   |   +-- base.py                 # Abstract NER model
|   |   +-- bert_ner.py             # BERT/RoBERTa/DistilBERT/XLM-R
|   |   +-- ensemble.py             # Weighted voting aggregator
|   |   +-- registry.py             # Model factory
|   |
|   +-- training/                   # Training pipeline
|   |   +-- trainer.py              # Training loop (AMP, grad accum)
|   |   +-- validator.py            # seqeval validation
|   |   +-- callbacks.py            # Early stopping, checkpoint, LR
|   |   +-- distributed.py          # DDP / DataParallel helpers
|   |
|   +-- active_learning/            # Active learning
|   |   +-- sampler.py              # Uncertainty sampling
|   |   +-- annotator.py            # LabelStudio integration
|   |   +-- retrainer.py            # Fine-tune workflow
|   |
|   +-- evaluation/                 # Evaluation suite
|   |   +-- metrics.py              # Per-entity P/R/F1
|   |   +-- report.py               # JSON/HTML reports
|   |   +-- error_analysis.py       # FP/FN breakdown
|   |
|   +-- inference/                  # Inference & serving
|   |   +-- pipeline.py             # HuggingFace NER pipeline
|   |   +-- onnx_exporter.py        # ONNX export + optimization
|   |   +-- quantizer.py            # Model quantization
|   |   +-- server.py               # FastAPI inference API
|   |
|   +-- mlops/                      # MLOps integrations
|   |   +-- experiment.py           # MLflow helpers
|   |   +-- data_version.py         # DVC integration
|   |   +-- orchestrator.py         # Prefect flow definitions
|   |   +-- monitoring.py           # Evidently + NannyML wrappers
|   |
|   +-- utils/                      # Utilities
|       +-- config.py               # YAML config loader
|       +-- logging.py              # Logging setup
│
+-- great_expectations/             # GX project skeleton
|   +-- expectations/               # Expectation suites
|   +-- checkpoints/                # Validation checkpoints
|   +-- plugins/                    # Custom plugins
│
+-- terraform/                      # Infrastructure as Code
|   +-- k8s-cluster.tf              # K8s provisioning
|   +-- minio.tf                    # Object storage
|   +-- postgresql.tf               # Database
|   +-- mlflow.tf                   # MLflow deployment
|   +-- prefect.tf                  # Prefect deployment
|   +-- kserve.tf                   # KServe deployment
|   +-- monitoring.tf               # Monitoring stack
│
+-- docker/                         # Dockerfiles
|   +-- Dockerfile.train            # Training image
|   +-- Dockerfile.serve            # Serving image
|   +-- Dockerfile.tokenizer        # Tokenizer image
│
+-- k8s/                            # K8s manifests
    +-- namespace.yaml
    +-- gpu-node-pool.yaml
    +-- secrets.yaml
```

---

## Implementation Phases

### Phase 1: Scaffold + Configs (Current)
- [x] Full directory structure
- [x] All YAML configuration files (7 configs)
- [x] `requirements.txt`, `pyproject.toml`, `Makefile`, `.gitignore`
- [x] `src/` package structure with `__init__.py` stubs
- [x] `main.py` CLI entry point
- [x] `great_expectations/` skeleton
- [x] Comprehensive `README.md`

### Phase 2: Entity Taxonomy + Data Generators
- `src/data/taxonomy.py` — Entity definitions, label maps, regex patterns
- `src/data/generators/base.py` — Abstract generator interface
- `src/data/generators/faker_generator.py` — Multi-locale Faker wrappers for 66 entity types
- `src/data/generators/template_generator.py` — Sentence template engine with slot-filling
- `src/data/generators/document_generator.py` — Multi-sentence document generation
- `src/data/generators/augmenter.py` — Synonym replacement, back-translation, entity permutation

### Phase 3: Great Expectations Setup
- GX data context initialization
- Expectation suites for synthetic data validation
- Entity type membership, BIO consistency, span overlap checks
- Checkpoint configuration for pre-training validation

### Phase 4: DVC + Data Pipeline
- `dvc.yaml` pipeline definition
- `src/data/labelers/bio_labeler.py` — Span-to-BIO token alignment
- `src/data/dataset.py` — PyTorch Dataset with Parquet loading + collator function
- Data sharding, serialization, and DVC integration

### Phase 5: MLflow Integration
- MLflow tracking server setup (self-hosted)
- `src/mlops/experiment.py` — Logging helpers
- Training callbacks for metric logging, artifact tracking
- Model registry configuration with stage transitions

### Phase 6: Prefect Flow
- `src/mlops/orchestrator.py` — Flow definitions
- Data generation → validation → training → evaluation → registration flow
- Task dependencies, caching, retry logic

### Phase 7: Model Definitions
- `src/models/base.py` — Abstract NER model interface
- `src/models/bert_ner.py` — BERT/RoBERTa/DistilBERT/XLM-R implementations
- `src/models/registry.py` — Model factory from config

### Phase 8: Training Loop
- `src/training/trainer.py` — Training loop with AMP, gradient accumulation, logging
- `src/training/validator.py` — seqeval-based evaluation
- `src/training/callbacks.py` — Early stopping, model checkpointing, LR scheduling
- `src/training/distributed.py` — DDP and DataParallel support

### Phase 9: Ensemble + Evaluation
- `src/models/ensemble.py` — Soft-voting ensemble aggregator
- `src/evaluation/metrics.py` — Per-entity P/R/F1, micro/macro averages
- `src/evaluation/report.py` — JSON/HTML classification reports
- `src/evaluation/error_analysis.py` — False positive/negative analysis

### Phase 10: ONNX Export + KServe
- `src/inference/onnx_exporter.py` — ONNX export with Optimum
- `src/inference/quantizer.py` — Dynamic/static quantization
- KServe `InferenceService` manifests
- Canary deployment configuration

### Phase 11: FastAPI Server
- `src/inference/pipeline.py` — HuggingFace NER pipeline wrapper
- `src/inference/server.py` — FastAPI application with Pydantic schemas
- `/predict`, `/predict/batch`, `/health`, `/metrics`, `/model/info` endpoints

### Phase 12: Monitoring
- `src/mlops/monitoring.py` — Evidently + NannyML wrappers
- Data drift detection reports
- Concept drift estimation
- Custom NER monitors (entity frequency, new entity emergence)

### Phase 13: Active Learning
- `src/active_learning/sampler.py` — Uncertainty sampling strategies
- `src/active_learning/annotator.py` — LabelStudio API integration
- `src/active_learning/retrainer.py` — Fine-tune workflow
- Active learning round automation

### Phase 14: Infrastructure
- `docker/Dockerfile.train` — Training image (PyTorch + Transformers + DVC)
- `docker/Dockerfile.serve` — Serving image (ONNX Runtime + FastAPI)
- `docker/Dockerfile.tokenizer` — Tokenizer image
- Terraform scripts for K8s, MinIO, PostgreSQL, MLflow, Prefect, KServe
- K8s manifests for GPU node pools, secrets, namespaces

### Phase 15: CI/CD + Docs
- `.gitlab-ci.yml` — Code CI, data CI, training CI, deploy CI pipelines
- GitLab runner registration for GPU jobs
- Pipeline documentation
- Final project documentation pass
---

## Configuration Reference

All configuration is in the `configs/` directory:

| File | Key Settings |
|---|---|
| `entities.yaml` | 66 entity definitions, regex patterns per locale, label scheme (BIO), total label count (133) |
| `data_generation.yaml` | Volume (5M), locales with weights (en_US 40%, en_IN 25%, en_GB 15%, en_AU 10%, en_CA 10%), generator mix (faker 40%, template 40%, document 20%), augmentation parameters |
| `model.yaml` | 4 model definitions, pretrained model paths, tokenizer settings, dropout, ensemble weights |
| `training.yaml` | Batch size (16 per GPU), effective batch size, LR (2e-5), epochs (5), FP16, gradient accumulation (2), early stopping (patience 3), DDP config |
| `active_learning.yaml` | Sampling strategy (entropy), budget (1000/round), LabelStudio URL, retrain trigger (1000+ labels), fine-tune parameters |
| `monitoring.yaml` | Evidently data drift thresholds (0.15), NannyML CBPE alert threshold (5% F1 drop), Slack/email alert channels |
| `serving.yaml` | KServe replica counts, autoscaler config, canary steps, ONNX providers, FastAPI port/rate-limit |

---

## Development

### Code Style

```bash
make lint        # ruff
make format      # ruff format
make typecheck   # mypy
```

### Testing

```bash
make test
```

### Branching Strategy

```bash
main           # Production-ready
staging        # Pre-production validation
develop        # Integration branch
feature/*      # Feature branches (e.g., feature/data-generator)
fix/*          # Bug fixes
```

### Adding a New Entity Type

1. Add entity definition to `configs/entities.yaml`
2. Implement Faker provider method in `src/data/generators/faker_generator.py`
3. Add sentence templates for the new entity
4. Add the entity to LabelStudio config in `configs/active_learning.yaml`
5. Update label maps in `src/data/taxonomy.py`
6. Regenerate data and retrain

---

## License

MIT License. See [LICENSE](LICENSE) for details.

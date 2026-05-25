# Implementation Roadmap: Confidential NER

This document details the technical implementation plans for all 4 milestones of the project. After your review and approval, this roadmap will be saved directly into the project workspace (e.g., `docs/implementation_roadmap.md`) and we will begin executing Milestone 1.

---

## Milestone 1: End-to-End Baseline (The "Walking Skeleton")
**Goal**: Establish a working pipeline from synthetic data generation to basic model training using a tiny subset of entities. This proves data flows correctly end-to-end.

### Proposed Changes
#### 1. Data Layer
- **`src/data/generators/faker_generator.py`**: Implement a generator using the `Faker` library for 3 entity types (`FIRST_NAME`, `LAST_NAME`, `EMAIL`). Generate text and character-level spans.
- **`src/data/labelers/bio_labeler.py`**: Align character spans to token-level BIO tags using HuggingFace `char_to_token`.
- **`src/data/dataset.py`**: Create a PyTorch `Dataset` that tokenizes the text and yields input IDs, attention masks, and BIO labels.

#### 2. Modeling Layer
- **`src/models/bert_ner.py`**: Implement a PyTorch wrapper for `AutoModelForTokenClassification` using `distilbert-base-uncased` mapped to our subset label space.

#### 3. Training & Integration
- **`src/training/trainer.py`**: Implement a basic local training loop (forward pass, CrossEntropy loss, backward pass, AdamW optimizer).
- **`main.py`**: Update `cmd_train` to instantiate the generator, dataset, model, and trainer, executing the loop in memory.

---

## Milestone 2: MLOps Foundation & Full Data
**Goal**: Scale data generation to all 66 entities, ensure data quality, and integrate tracking systems for reproducibility.

### Proposed Changes
#### 1. Scaled Data Generation
- **`src/data/generators/faker_generator.py`**: Expand Faker providers to cover all 66 entities across multiple locales.
- **`src/data/generators/template_generator.py`**: Implement slot-filling templates (e.g., "My SSN is {SSN}") to inject context around entities.
- **`src/data/generators/augmenter.py`**: Integrate `nlpaug` for synonym replacement and noise injection.

#### 2. Data Quality (Great Expectations)
- **`great_expectations/`**: Initialize GX context. Create expectation suites checking for:
  - Valid BIO schema transitions (no `I-` without `B-`).
  - No overlapping entity spans.

#### 3. MLOps Integration
- **`src/mlops/experiment.py`**: Integrate `mlflow` to log hyperparameters, metrics, and register models.
- **`src/mlops/data_version.py`**: Integrate `dvc` to version the generated Parquet datasets to MinIO/S3.
- **`src/mlops/orchestrator.py`**: Wrap the entire pipeline (Generate -> Validate -> Train) into a `Prefect` flow.

---

## Milestone 3: Advanced Modeling & Serving
**Goal**: Train state-of-the-art ensemble models and deploy them for inference.

### Proposed Changes
#### 1. Advanced Models
- **`src/models/bert_ner.py`**: Extend model factory to support `roberta-base` and `xlm-roberta-base`.
- **`src/models/ensemble.py`**: Implement a soft-voting ensemble aggregator to combine predictions from multiple base models.
- **`src/evaluation/metrics.py`**: Implement `seqeval` integration for strict entity-level Precision, Recall, and F1 scoring.

#### 2. Optimization & Serving
- **`src/inference/onnx_exporter.py`**: Use `optimum` to export the PyTorch ensemble to ONNX format, applying dynamic quantization.
- **`src/inference/server.py`**: Build a `FastAPI` application with endpoints `/predict` and `/predict/batch`.
- **`docker/Dockerfile.serve`**: Finalize the serving container and KServe deployment manifests.

---

## Milestone 4: Production Monitoring & Active Learning
**Goal**: Ensure production resilience by monitoring for drift and implementing a human-in-the-loop feedback cycle.

### Proposed Changes
#### 1. Monitoring
- **`src/mlops/monitoring.py`**: 
  - Integrate `Evidently` to monitor data distribution shift in incoming text.
  - Integrate `NannyML` for Confidence-Based Performance Estimation (CBPE) to detect concept drift when ground truth isn't available.

#### 2. Active Learning
- **`src/active_learning/sampler.py`**: Implement uncertainty sampling (e.g., maximum entropy) to select the most difficult predictions from production traffic.
- **`src/active_learning/annotator.py`**: Push selected low-confidence samples to a `LabelStudio` project via its SDK for human review.
- **`src/active_learning/retrainer.py`**: Implement a workflow to pull newly annotated data from LabelStudio and trigger a fine-tuning run.

---

## User Review Required
> [!IMPORTANT]
> - Do you approve of the technical implementation plans for **all 4 milestones**?
> - Upon approval, I will save this entire plan to `docs/implementation_roadmap.md` in the working directory.
> - After saving, we will begin executing the steps outlined in **Milestone 1**.

# Implementation Plan: Milestone 2 (MLOps Foundation & Full Data)

This revised plan outlines the specific tasks required to complete Milestone 2. We will scale data generation to 66 entities, ensure data quality through Great Expectations, implement MLflow tracking, and build a highly flexible, configuration-driven orchestration layer supporting Prefect, Airflow, and Dagster.

## Proposed Changes

### 1. Full Data Taxonomy & Generation
#### [NEW] `src/data/taxonomy.py`
- Parse `configs/entities.yaml` to dynamically build the 133-label BIO map.

#### [MODIFY] `src/data/generators/faker_generator.py`
- Refactor the baseline generator to implement comprehensive Faker providers (e.g., `ssn`, `credit_card_number`, `ipv4`) for all 8 categories of sensitive data across multiple locales.
- Upgrade the templating engine to be regex/token-aware, making it robust against string replacement collisions.

### 2. Dataset Scaling & DVC Integration
#### [MODIFY] `src/data/dataset.py`
- Transition the `NERDataset` to write/load from chunked Parquet files using HuggingFace `datasets` to avoid memory constraints (OOM) at the 5M sample scale.

#### [NEW] `src/mlops/data_version.py` & `dvc.yaml`
- Initialize DVC programmatically.
- Define a DVC pipeline step that tracks and hashes the generated Parquet files, allowing us to version the synthetic data reliably.

### 3. Data Quality (Great Expectations)
#### [NEW] `src/data/validation/suites.py`
- Initialize a Great Expectations context to run against the generated Parquet files.
- **Checks**:
  - Column schema validation (`input_ids`, `attention_mask`, `labels`).
  - Label validity (`0` to `132`, or `-100`).
  - BIO consistency validation (flagging `I-` tags without a preceding `B-` or `I-` tag).

### 4. Experiment Tracking (MLflow)
#### [NEW] `src/mlops/experiment.py`
- Set up MLflow tracking context.
- Implement wrappers to log model hyperparameter configurations from `training.yaml`.

#### [MODIFY] `src/training/trainer.py`
- Integrate MLflow logging directly into the training loop to record epoch loss.
- Add evaluation hooks using `seqeval` to calculate Precision, Recall, and F1 per entity type, logging these to MLflow.

### 5. Multi-Option Workflow Orchestration
We will introduce a configuration-driven orchestration layer allowing the user to seamlessly switch between Prefect, Airflow, and Dagster.

#### [NEW] `src/mlops/orchestrators/base.py`
- Define an abstract `PipelineOrchestrator` base class with methods for `generate_data`, `validate_data`, and `train_model`.

#### [NEW] `src/mlops/orchestrators/prefect_orch.py`
- Implement Prefect `@flow` and `@task` decorators for the pipeline stages.

#### [NEW] `src/mlops/orchestrators/airflow_orch.py`
- Implement the pipeline as Airflow `PythonOperator` tasks tied to a DAG definition.

#### [NEW] `src/mlops/orchestrators/dagster_orch.py`
- Implement the pipeline using Dagster `@asset` and `@op` / `@job` concepts.

#### [NEW] `src/mlops/orchestrators/factory.py`
- Implement `get_orchestrator(config_name)` to instantiate the correct orchestrator based on the configuration file.

#### [MODIFY] `main.py`
- Update the CLI commands to utilize the `OrchestratorFactory`. For example, `python main.py pipeline run --orchestrator airflow` will dynamically route the pipeline execution through the selected framework.

## User Review Required
> [!IMPORTANT]
> - Do you approve of this revised technical approach, specifically the multi-orchestrator factory pattern?
> - Are there any specific parameters or configurations you want exposed for the Airflow or Dagster integrations?

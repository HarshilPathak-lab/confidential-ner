# Milestone 2 Improvement Areas

Following the successful execution of Milestone 2 (MLOps Foundation & Full Data), we have identified several architectural and technical debt areas. To achieve true production-grade resilience, the following improvements (at least 5 per module) are recommended:

## 1. Data Taxonomy (`src/data/taxonomy.py`)
1.  **YAML Parsing Caching**: `yaml.safe_load` runs on every instantiation. Implement `functools.lru_cache` to prevent redundant disk I/O when referenced by multiple orchestrator nodes.
2.  **Schema Validation**: The module implicitly trusts the YAML structure. Integrate `pydantic` to validate that `configs/entities.yaml` strictly adheres to the required schema (e.g., ensuring `name` and `category` exist).
3.  **Locale-Specific Subsets**: Currently builds a global label map. Allow dynamic taxonomy generation based on active locales (e.g., dropping `AADHAAR` if only generating `en_US` data).
4.  **Hierarchical Taxonomies**: Support tree-based taxonomies rather than purely flat maps to allow the model to learn category-level generalizations (e.g., `GOVERNMENT_ID` -> `SSN`).
5.  **Dynamic ID Reassignment Tracking**: If an entity is removed from the YAML, IDs shift. Implement a hash-based mechanism to track ID changes to prevent corrupting previously trained models.

## 2. Data Generation Expansion (`src/data/generators/faker_generator.py`)
1.  **Multiprocessing Integration**: Generating 5 million records sequentially is a bottleneck. Integrate Python's `multiprocessing` pool or Ray to parallelize faker generation across CPU cores.
2.  **Weighted Provider Probabilities**: Currently relies on `random.choice(providers)`. Allow the YAML configuration to specify weights, so primary providers are chosen more frequently than rare fallback providers.
3.  **Context-Aware Text Synthesis**: Templates are currently static. Integrate an LLM (like Llama 3 via an API) for dynamic context generation, ensuring the surrounding text heavily masks the entity predictably.
4.  **Locale Blending Constraints**: Prevent illogical blending, such as generating an Indian `PAN` card number paired with a standard US `ZIP_CODE` in the same logical document template.
5.  **Faker Instance Caching**: Instantiating multi-locale `Faker` objects is memory-intensive. Cache the instances at the module level rather than attaching them to class state.

## 3. Data Versioning (`src/mlops/data_version.py`)
1.  **Remote Storage Sync**: The DVC wrapper currently only adds files locally. Expand the wrapper to automatically run `dvc push` to MinIO or AWS S3 based on environment variables.
2.  **DVC Pipeline Declarations**: Rather than just tracking files, use DVC's Python API to programmatically generate `dvc.yaml` stages, explicitly linking the generation script, configuration hashes, and output Parquet files.
3.  **Metric Diff Viewing**: Implement a helper function to run `dvc metrics diff` programmatically, allowing the orchestration layer to halt if data distribution changes significantly between versions.
4.  **Automated Tagging**: Integrate with the Git wrapper to automatically create Git tags (e.g., `data-v1.2.0`) matching the DVC commit hashes for strict traceability.
5.  **Branch-Specific Tracking**: Configure DVC isolated workspaces so that experimental generation parameters on feature branches don't overwrite production S3 paths.

## 4. Data Validation (`src/data/validation/suites.py`)
1.  **Data Docs Generation**: Automatically build and host Great Expectations (GX) HTML Data Docs to an internal server so data engineers can visually inspect validation failures.
2.  **Alerting Integrations**: Wire validation failures directly to Slack, Microsoft Teams, or PagerDuty webhooks to notify the team immediately if a data generation run produces invalid schemas.
3.  **Custom Regex Expectations**: Expand beyond standard GX checks by writing custom Expectations that validate specific strings against the regex patterns defined in `entities.yaml`.
4.  **Statistical Distributional Drift**: Add checks using Kullback-Leibler (KL) divergence to ensure that the distribution of entities in the current run matches the historical baseline within a tolerance margin.
5.  **Automated Profiling**: Use GX's automated profiler to bootstrap baseline expectations from a trusted golden dataset, rather than hardcoding threshold values.

## 5. Experiment Tracking (`src/mlops/experiment.py`)
1.  **PyTorch Autologging**: Enable `mlflow.pytorch.autolog()` to automatically capture model architecture, optimizer states, and tensorboard logs without manual tracking code.
2.  **Artifact Remote Mapping**: Currently defaults to a local SQLite DB. Ensure artifact URIs strictly map to the central S3 bucket so models can be downloaded by serving instances.
3.  **Model Registry Transitions**: Implement API calls to automatically transition models in the MLflow Registry (e.g., `None` -> `Staging`) if they exceed a certain F1 score threshold on the test set.
4.  **Cross-Run Metric Reporting**: Build a utility that compares the current run's metrics against the "best" model in the registry and generates a markdown summary.
5.  **Hyperparameter Sweeping**: Integrate Optuna with MLflow to manage and log large-scale hyperparameter tuning runs seamlessly.

## 6. Workflow Orchestration (`src/mlops/orchestrators/*`)
1.  **Dependency Injection for Params**: Orchestrators currently accept a single `config_args` dict. Transition to strict dependency injection using `pydantic` schemas for parameter validation across all orchestrators.
2.  **Native Retry Policies**: Abstract retry, backoff, and timeout logic into the base class so that Airflow, Dagster, and Prefect implement identical resilience logic.
3.  **XCom / State Standardization**: Ensure that passing data state (like file paths or DVC hashes) between tasks behaves identically regardless of whether Airflow XComs or Dagster Assets are used.
4.  **Distributed Execution Backends**: Extend the orchestrator integrations to explicitly support distributed compute engines (e.g., Celery for Airflow, Dask for Prefect) rather than local execution.
5.  **Dynamic DAG Generation**: For Airflow, read `training.yaml` to dynamically generate tasks (e.g., generating parallel training nodes if multiple models are specified in the config).

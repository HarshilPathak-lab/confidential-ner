from .base import PipelineOrchestrator
from src.pipeline.steps import run_generation_step, run_validation_step, run_training_step

try:
    from dagster import asset, materialize
except ImportError:
    asset = lambda f: f
    def materialize(*args, **kwargs): pass

@asset
def synthetic_data():
    print("[Dagster] Generating data...")
    return run_generation_step(volume=100, output_path="data/raw/synthetic_data.parquet")

@asset
def validated_data(synthetic_data: str):
    print("[Dagster] Validating data...")
    return run_validation_step(synthetic_data)

@asset
def trained_model(validated_data: str):
    print("[Dagster] Training model...")
    run_training_step(validated_data, "distilbert-base-uncased", 3)
    return True

class DagsterOrchestrator(PipelineOrchestrator):
    def run_pipeline(self, config_args: dict):
        print("Starting Dagster orchestration materialization...")
        try:
            materialize([synthetic_data, validated_data, trained_model])
        except Exception as e:
            print(f"[Dagster fallback] Executing stubs (Dagster failed to materialize: {e})")

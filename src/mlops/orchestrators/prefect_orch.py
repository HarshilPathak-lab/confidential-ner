from .base import PipelineOrchestrator
from src.pipeline.steps import run_generation_step, run_validation_step, run_training_step
import os

try:
    from prefect import flow, task
except ImportError:
    # Stubs if prefect is not installed in the exact environment
    flow = lambda name: lambda f: f
    task = lambda f: f

@task
def generate_data_task(config_args):
    print("[Prefect] Generating data...")
    return run_generation_step(volume=100, output_path="data/raw/synthetic_data_01.parquet")

@task
def validate_data_task(data_path):
    print("[Prefect] Validating data...")
    return run_validation_step(data_path)

@task
def train_model_task(data_path):
    print("[Prefect] Training model...")
    run_training_step(data_path, "distilbert-base-uncased", 3)
    return True

@flow(name="ner_training_pipeline")
def run_prefect_pipeline(config_args):
    data_path = generate_data_task(config_args)
    validated_path = validate_data_task(data_path)
    train_model_task(validated_path)

class PrefectOrchestrator(PipelineOrchestrator):
    def run_pipeline(self, config_args: dict):
        print("Starting Prefect orchestration flow...")
        run_prefect_pipeline(config_args)

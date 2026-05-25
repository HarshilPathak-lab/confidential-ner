from .base import PipelineOrchestrator
import subprocess
import os

class AirflowOrchestrator(PipelineOrchestrator):
    def run_pipeline(self, config_args: dict):
        print("Starting Airflow orchestration...")
        env = os.environ.copy()
        env['AIRFLOW_HOME'] = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../'))
        
        try:
            print("[Airflow] Running DAG test for ner_training_pipeline...")
            subprocess.run(["airflow", "dags", "test", "ner_training_pipeline", "2026-01-01"], env=env, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("[Airflow] Airflow CLI not available or failed. Falling back to direct execution for dev...")
            from src.pipeline.steps import run_generation_step, run_validation_step, run_training_step
            data_path = run_generation_step(volume=100, output_path="data/raw/synthetic_data.parquet")
            run_validation_step(data_path)
            run_training_step(data_path, "distilbert-base-uncased", 3)

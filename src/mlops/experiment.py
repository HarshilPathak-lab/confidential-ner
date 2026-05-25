import mlflow
import os

class ExperimentTracker:
    def __init__(self, experiment_name="confidential-ner"):
        self.experiment_name = experiment_name
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        
    def start_run(self, run_name=None):
        return mlflow.start_run(run_name=run_name)
        
    def log_params(self, params: dict):
        mlflow.log_params(params)
        
    def log_metric(self, key: str, value: float, step: int = None):
        mlflow.log_metric(key, value, step=step)

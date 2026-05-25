from .base import PipelineOrchestrator
from .prefect_orch import PrefectOrchestrator
from .airflow_orch import AirflowOrchestrator
from .dagster_orch import DagsterOrchestrator

class OrchestratorFactory:
    @staticmethod
    def get_orchestrator(name: str) -> PipelineOrchestrator:
        name = name.lower()
        if name == "prefect":
            return PrefectOrchestrator()
        elif name == "airflow":
            return AirflowOrchestrator()
        elif name == "dagster":
            return DagsterOrchestrator()
        else:
            raise ValueError(f"Unknown orchestrator: {name}")

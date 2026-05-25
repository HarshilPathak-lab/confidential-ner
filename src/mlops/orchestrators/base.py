from abc import ABC, abstractmethod

class PipelineOrchestrator(ABC):
    @abstractmethod
    def run_pipeline(self, config_args: dict):
        """Execute the end-to-end pipeline."""
        pass

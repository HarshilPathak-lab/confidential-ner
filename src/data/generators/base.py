from abc import ABC, abstractmethod
from typing import List, Dict, Any

class DataGenerator(ABC):
    @abstractmethod
    def generate(self, volume: int) -> List[Dict[str, Any]]:
        pass

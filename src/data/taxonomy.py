import yaml
from pathlib import Path
from typing import Dict, List

def load_entities_config() -> dict:
    config_path = Path(__file__).parents[2] / "configs" / "entities.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

class Taxonomy:
    def __init__(self):
        self.config = load_entities_config()
        self.entities = [e["name"] for e in self.config.get("entities", [])]
        
    def get_label_map(self) -> Dict[str, int]:
        label_map = {"O": 0}
        idx = 1
        for entity in self.entities:
            label_map[f"B-{entity}"] = idx
            idx += 1
            label_map[f"I-{entity}"] = idx
            idx += 1
        return label_map
        
    def get_id2label(self) -> Dict[int, str]:
        return {v: k for k, v in self.get_label_map().items()}

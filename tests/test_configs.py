import pytest
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from main import load_config, CONFIG_DIR

def test_config_dir_exists():
    assert CONFIG_DIR.exists()
    assert CONFIG_DIR.is_dir()

@pytest.mark.parametrize("config_name", [
    "active_learning.yaml",
    "data_generation.yaml",
    "entities.yaml",
    "model.yaml",
    "monitoring.yaml",
    "serving.yaml",
    "training.yaml"
])
def test_configs_load_successfully(config_name):
    config = load_config(config_name)
    assert isinstance(config, dict)
    assert len(config) > 0

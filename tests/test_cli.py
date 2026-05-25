import pytest
import subprocess
import sys
from pathlib import Path

def test_cli_help():
    # Test that the CLI runs and shows help without error
    result = subprocess.run(
        [sys.executable, "main.py", "--help"],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).parent.parent)
    )
    assert result.returncode == 0
    assert "Confidential NER" in result.stdout

def test_cli_missing_command():
    # Test that running without a command exits with 1
    result = subprocess.run(
        [sys.executable, "main.py"],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).parent.parent)
    )
    assert result.returncode == 1
    assert "usage:" in result.stdout

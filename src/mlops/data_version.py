import subprocess
from pathlib import Path

class DataVersionControl:
    def __init__(self, repo_path: str = "."):
        self.repo_path = Path(repo_path)
        
    def init_dvc(self):
        """Initialize DVC in the repository if not already initialized."""
        if not (self.repo_path / ".dvc").exists():
            print("Initializing DVC...")
            subprocess.run(["uv", "run", "python", "-m", "dvc", "init"], cwd=self.repo_path, check=True)
            
    def add_data(self, data_path: str):
        """Add a file or directory to DVC tracking."""
        print(f"Tracking {data_path} with DVC...")
        subprocess.run(["uv", "run", "python", "-m", "dvc", "add", data_path], cwd=self.repo_path, check=True)
        
    def commit(self, message: str):
        """Git commit the DVC tracking files."""
        # This assumes git is already initialized
        subprocess.run(["git", "add", "*.dvc", ".gitignore"], cwd=self.repo_path, check=True)
        subprocess.run(["git", "commit", "-m", message], cwd=self.repo_path, check=False)

from __future__ import annotations
from pathlib import Path
import joblib
from typing import Dict

class ModelStore:
    """Persist/restore dict of models."""
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, models: Dict[str, object], name: str = "per_axis.joblib") -> Path:
        path = self.base_dir / name
        joblib.dump(models, path)
        return path

    def load(self, name: str = "per_axis.joblib"):
        return joblib.load(self.base_dir / name)

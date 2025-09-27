from __future__ import annotations
from sklearn.linear_model import LinearRegression
from typing import Callable

class ModelSelector:
    """Factory for estimators."""
    def __init__(self, algo: str = "linear"):
        self.algo = algo

    def factory(self) -> Callable[[], object]:
        if self.algo == "linear":
            return lambda: LinearRegression()
        raise ValueError(f"Unknown model: {self.algo}")

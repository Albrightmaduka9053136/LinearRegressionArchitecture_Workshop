from __future__ import annotations
from typing import Dict, Iterable
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score

class AxisTrainer:
    """Fits one regressor per axis on feature t_seconds."""
    def __init__(self, model_factory, feature: str = "t_seconds",
                 axes: Iterable[str] = ("axis1","axis2","axis3","axis4","axis5","axis6","axis7","axis8")):
        self.model_factory = model_factory
        self.feature = feature
        self.axes = tuple(axes)
        self.models: Dict[str, object] = {}

    def fit(self, train_df: pd.DataFrame) -> Dict[str, object]:
        X = train_df[[self.feature]]
        for ax in self.axes:
            if ax in train_df.columns:
                m = self.model_factory()
                y = train_df[ax]
                m.fit(X, y)
                self.models[ax] = m
        return self.models

    def params_df(self, train_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        X = train_df[[self.feature]]
        for ax, m in self.models.items():
            y_true = train_df[ax]
            y_pred = m.predict(X)
            try:
                coef = float(np.ravel(getattr(m, "coef_", [None]))[0])
            except Exception:
                coef = None
            intercept = getattr(m, "intercept_", None)
            rows.append({
                "axis": ax,
                "coef": coef,
                "intercept": float(intercept) if intercept is not None else None,
                "r2_train": float(r2_score(y_true, y_pred))
            })
        return pd.DataFrame(rows).sort_values("axis")

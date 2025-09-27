from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Dict, Tuple

class Evaluator:
    """Predictions, residuals, thresholds, and alerting."""
    def __init__(self, feature: str = "t_seconds", k_min: float = 2.0, k_max: float = 3.0):
        self.feature = feature
        self.k_min = k_min
        self.k_max = k_max

    def predict(self, models: Dict[str, object], df: pd.DataFrame) -> pd.DataFrame:
        X = df[[self.feature]]
        preds = {ax: m.predict(X) for ax, m in models.items()}
        return pd.DataFrame(preds, index=df.index)

    def residuals(self, y_true: pd.DataFrame, y_pred: pd.DataFrame) -> pd.DataFrame:
        common = list(set(y_true.columns).intersection(y_pred.columns))
        return y_true[common] - y_pred[common]

    def thresholds(self, res_df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        stats = res_df.agg(["mean","std"])
        mins = stats.loc["mean"] - self.k_min * stats.loc["std"]
        maxs = stats.loc["mean"] + self.k_max * stats.loc["std"]
        return mins, maxs

    def alerts(self, df_times: pd.Series, res_df: pd.DataFrame,
               mins: pd.Series, maxs: pd.Series) -> pd.DataFrame:
        rows = []
        for ax in res_df.columns:
            r = res_df[ax]
            lo, hi = mins[ax], maxs[ax]
            mask = (r < lo) | (r > hi)
            if mask.any():
                for idx in res_df.index[mask]:
                    rows.append({"time_s": float(df_times.loc[idx]),
                                 "axis": ax,
                                 "residual": float(r.loc[idx]),
                                 "min_thresh": float(lo),
                                 "max_thresh": float(hi)})
        return pd.DataFrame(rows).sort_values(["time_s","axis"])

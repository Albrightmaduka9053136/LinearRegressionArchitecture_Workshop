from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Iterable, Tuple

class Preprocessor:
    """Cleans/structures the dataset for modeling."""
    def __init__(self, time_col: str = "time",
                 axes: Iterable[str] = ("axis1","axis2","axis3","axis4","axis5","axis6","axis7","axis8")):
        self.time_col = time_col
        self.axes = tuple(axes)

    def safe_time(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if np.issubdtype(out[self.time_col].dtype, np.datetime64):
            t = out[self.time_col].view("int64") / 1e9
        else:
            t = pd.to_datetime(out[self.time_col], errors="coerce").view("int64") / 1e9
        out["t_seconds"] = t.astype(float)
        return out

    def numeric_axes(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in self.axes:
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce")
        return out

    def split_by_time(self, df: pd.DataFrame, frac: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
        df = df.sort_values("t_seconds").reset_index(drop=True)
        cut = int(len(df) * frac)
        return df.iloc[:cut].copy(), df.iloc[cut:].copy()

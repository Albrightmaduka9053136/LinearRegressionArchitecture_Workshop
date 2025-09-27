from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import pandas as pd

from paths import (
    TRAIN_CSV, TEST_CSV, EXPTS_DIR, TABLES_DIR, MODELS_DIR, SUMMARY_CSV
)
from DataExtractionAnalysis.data_loader import DataLoader
from DataPreparation.preprocessing import Preprocessor
from ModelSelection.model_selection import ModelSelector
from ModelTraining.train import AxisTrainer
from ModelEvaluationValidation.evaluation import Evaluator
from TrainedMLModel.save_model import ModelStore

@dataclass
class PipelineConfig:
    train_csv: Path = TRAIN_CSV
    test_csv: Path = TEST_CSV  # optional, can be absent
    experiments_dir: Path = EXPTS_DIR
    tables_dir: Path = TABLES_DIR
    models_dir: Path = MODELS_DIR
    algo: str = "linear"
    k_min: float = 2.0
    k_max: float = 3.0
    time_col: str = "time"
    axes: tuple = ("axis1","axis2","axis3","axis4","axis5","axis6","axis7","axis8")

class Orchestrator:
    """Coordinates the full run using class-based modules."""
    def __init__(self, cfg: PipelineConfig = PipelineConfig()):
        self.cfg = cfg
        self.loader = DataLoader()
        self.prep   = Preprocessor(time_col=cfg.time_col, axes=cfg.axes)
        self.selector = ModelSelector(algo=cfg.algo)
        self.trainer  = AxisTrainer(self.selector.factory(), axes=cfg.axes)
        self.eval     = Evaluator(k_min=cfg.k_min, k_max=cfg.k_max)
        self.store    = ModelStore(cfg.models_dir)

    def _write_csv(self, df: pd.DataFrame, name: str) -> Path:
        path = self.cfg.tables_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return path

    def run(self) -> dict:
        # 1) Load
        df = self.loader.from_csv(self.cfg.train_csv)

        # 2) Prep
        df = self.prep.numeric_axes(self.prep.safe_time(df))
        train_df, test_df = self.prep.split_by_time(df, frac=0.8)

        # 3) Train
        models = self.trainer.fit(train_df)
        params = self.trainer.params_df(train_df)
        self._write_csv(params, "model_params.csv")

        # 4) Evaluate on train
        yhat_train = self.eval.predict(models, train_df)
        ytrue_train = train_df[yhat_train.columns]
        res_train = self.eval.residuals(ytrue_train, yhat_train)
        self._write_csv(res_train.reset_index(drop=True), "train_residuals.csv")

        # 5) Evaluate on test (if available)
        if not test_df.empty:
            yhat_test = self.eval.predict(models, test_df)
            ytrue_test = test_df[yhat_test.columns]
            res_test = self.eval.residuals(ytrue_test, yhat_test)
            self._write_csv(res_test.reset_index(drop=True), "test_residuals.csv")
        else:
            res_test = pd.DataFrame()

        # 6) Thresholds from TRAIN residuals
        mins, maxs = self.eval.thresholds(res_train)
        thr = pd.DataFrame({"axis": mins.index, "minC": mins.values, "maxC": maxs.values})
        self._write_csv(thr, "thresholds.csv")

        # 7) Alerts on TEST (preferred) else TRAIN
        base = test_df if not test_df.empty else train_df
        res_base = res_test if not res_test.empty else res_train
        alerts = self.eval.alerts(base["t_seconds"], res_base, mins, maxs)
        self._write_csv(alerts, "alerts_log.csv")

        # 8) Summary dashboard
        summary = pd.DataFrame([{
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "n_models": len(models),
            "n_alerts": len(alerts),
            "algo": self.cfg.algo,
            "k_min": self.cfg.k_min,
            "k_max": self.cfg.k_max
        }])
        summary.to_csv(SUMMARY_CSV, index=False)

        # 9) Persist models
        model_path = self.store.save(models)

        return {
            "models_path": str(model_path),
            "params_csv": str(self.cfg.tables_dir / "model_params.csv"),
            "train_residuals_csv": str(self.cfg.tables_dir / "train_residuals.csv"),
            "test_residuals_csv": str(self.cfg.tables_dir / "test_residuals.csv"),
            "thresholds_csv": str(self.cfg.tables_dir / "thresholds.csv"),
            "alerts_log_csv": str(self.cfg.tables_dir / "alerts_log.csv"),
            "summary_csv": str(SUMMARY_CSV)
        }

if __name__ == "__main__":
    report = Orchestrator().run()
    print("Done. Artifacts:", report)

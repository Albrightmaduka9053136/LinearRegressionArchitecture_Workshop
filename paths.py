from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR   = ROOT / "data"
RAW_DIR    = DATA_DIR / "raw"
PROC_DIR   = DATA_DIR / "processed"
EXPTS_DIR  = ROOT / "experiments"
PLOTS_DIR  = EXPTS_DIR / "plots"
TABLES_DIR = EXPTS_DIR / "tables"
LOGS_DIR   = EXPTS_DIR / "logs"

TRAIN_CSV   = RAW_DIR  / "original_training_data.csv"
TEST_CSV    = PROC_DIR / "synthetic_data.csv"
SUMMARY_CSV = EXPTS_DIR / "summary_dashboard.csv"

for d in [RAW_DIR, PROC_DIR, PLOTS_DIR, TABLES_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

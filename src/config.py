from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
OUTPUT = Path(os.getenv("OUTPUT_DIR", str(ROOT / "reports")))
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_NAME = "bike-rental-regressor"
SEED = 42
TRAIN_END = "2011-02-15"
PRODUCTION_START = "2011-03-01"
NUMERIC = ["temp", "atemp", "hum", "windspeed"]
CATEGORICAL = ["season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "cnt"

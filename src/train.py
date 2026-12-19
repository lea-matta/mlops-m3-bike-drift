"""Train one gradient-boosting model, log validation baseline, and promote to champion."""
import json
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from .config import *
from .data import load_data, split

def train():
    train_df, val, _ = split(load_data())
    model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=.05, random_state=SEED, loss="squared_error")
    model.fit(train_df[FEATURES], train_df[TARGET])
    val["prediction"] = model.predict(val[FEATURES]).clip(min=0)
    mae = float(mean_absolute_error(val[TARGET], val.prediction))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("M3 Bike Sharing")
    with mlflow.start_run(run_name="Gradient boosting baseline") as run:
        mlflow.log_params({**model.get_params(), "training_end_exclusive": TRAIN_END, "production_start": PRODUCTION_START,
                           "train_rows": len(train_df), "validation_rows": len(val)})
        mlflow.log_metric("validation_mae", mae)
        val.to_csv(OUTPUT / "validation_reference.csv", index=False)
        mlflow.log_artifact(str(OUTPUT / "validation_reference.csv"), "reference")
        mlflow.log_dict({"features": FEATURES, "validation_mae": mae, "seed": SEED}, "reference/metadata.json")
        result = mlflow.sklearn.log_model(model, artifact_path="model", signature=infer_signature(train_df[FEATURES], model.predict(train_df[FEATURES])),
                                          input_example=train_df[FEATURES].head(3))
        version = mlflow.register_model(result.model_uri, MODEL_NAME)
        client = MlflowClient()
        client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
        client.set_model_version_tag(MODEL_NAME, version.version, "reference_artifact", "reference/validation_reference.csv")
        info = {"model": MODEL_NAME, "version": str(version.version), "run_id": run.info.run_id, "validation_mae": mae,
                "train_rows": len(train_df), "validation_rows": len(val), "seed": SEED, "training_end_exclusive":TRAIN_END,
                "production_start": PRODUCTION_START}
        (OUTPUT / "model_info.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2))

if __name__ == "__main__":
    train()

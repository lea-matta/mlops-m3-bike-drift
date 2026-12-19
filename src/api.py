"""Serve a pinned MLflow champion. Reload the service after a promotion."""
from contextlib import asynccontextmanager
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from .config import *

class Features(BaseModel):
    season: int = Field(ge=1, le=4)
    mnth: int = Field(ge=1, le=12)
    hr: int = Field(ge=0, le=23)
    holiday: int = Field(ge=0, le=1)
    weekday: int = Field(ge=0, le=6)
    workingday: int = Field(ge=0, le=1)
    weathersit: int = Field(ge=1, le=4)
    temp: float = Field(ge=0, le=1)
    atemp: float = Field(ge=0, le=1)
    hum: float = Field(ge=0, le=1)
    windspeed: float = Field(ge=0, le=1)

class Batch(BaseModel):
    records: list[Features] = Field(min_length=1, max_length=1000)

@asynccontextmanager
async def lifespan(app):
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    v = client.get_model_version_by_alias(MODEL_NAME, "champion")
    app.state.model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{v.version}")
    app.state.version = str(v.version)
    app.state.run_id = v.run_id
    yield

app = FastAPI(title="M3 Bike Rental Inference", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ready", "model": MODEL_NAME, "model_version": app.state.version, "run_id": app.state.run_id}

def predict_records(records):
    frame = pd.DataFrame([r.model_dump() for r in records], columns=FEATURES)
    return app.state.model.predict(frame).clip(min=0).tolist()

@app.post("/predict")
def predict(one: Features):
    return {"prediction": predict_records([one])[0], "model_version": app.state.version, "run_id": app.state.run_id}

@app.post("/predict/batch")
def predict_batch(batch: Batch):
    return {"predictions": predict_records(batch.records), "model_version": app.state.version, "run_id": app.state.run_id}

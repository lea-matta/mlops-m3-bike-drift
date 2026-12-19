"""Chronologically replay production observations through the real inference API."""
import argparse
import time
import requests
import pandas as pd
from .config import *
from .data import load_data, split

def replay(api, rate, batch_size, end=None):
    if rate < 0 or not 1 <= batch_size <= 1000:
        raise ValueError("Rate must be nonnegative and batch size between 1 and 1000")
    _, _, df = split(load_data())
    if end:
        df = df[df.timestamp < pd.Timestamp(end)]
    if df.empty:
        raise ValueError("No production data selected")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    expected = session.get(f"{api}/health", timeout=15)
    expected.raise_for_status()
    champion = expected.json()
    results = []
    for offset in range(0, len(df), batch_size):
        part = df.iloc[offset:offset+batch_size].copy()
        t0 = time.monotonic()
        # Inputs only; true counts join after prediction, simulating hourly labels.
        response = session.post(f"{api}/predict/batch", json={"records": part[FEATURES].to_dict("records")}, timeout=60)
        response.raise_for_status()
        record = response.json()
        if (record["model_version"], record["run_id"]) != (champion["model_version"], champion["run_id"]):
            raise RuntimeError("Model changed during replay")
        if len(record["predictions"]) != len(part):
            raise RuntimeError("Prediction count mismatch")
        part["prediction"] = record["predictions"]
        part["model_version"] = record["model_version"]
        part["run_id"] = record["run_id"]
        results.append(part)
        if rate:
            time.sleep(max(0, len(part)/rate - (time.monotonic()-t0)))
    output = pd.concat(results, ignore_index=True)
    output.to_csv(OUTPUT / "predictions.csv", index=False)
    print(f"Replayed {len(output)} hourly rows through FastAPI, champion version {champion['model_version']}.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://127.0.0.1:8000")
    p.add_argument("--rate", type=float, default=0, help="Rows per second; 0 means as fast as possible")
    p.add_argument("--batch-size", type=int, default=168)
    p.add_argument("--end", help="Exclusive date for shortened demo")
    a = p.parse_args()
    replay(a.api.rstrip("/"), a.rate, a.batch_size, a.end)

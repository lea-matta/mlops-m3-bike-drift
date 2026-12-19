#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
PORT="${API_PORT:-8000}"
TRACK_PORT="${MLFLOW_PORT:-5000}"
export MLFLOW_TRACKING_URI="http://127.0.0.1:$TRACK_PORT"
export OUTPUT_DIR="${OUTPUT_DIR:-$PWD/reports}"
mkdir -p .local-state "$OUTPUT_DIR"
mlflow server --host 127.0.0.1 --port "$TRACK_PORT" --backend-store-uri "sqlite:///$PWD/.local-state/mlflow.db" --artifacts-destination "$PWD/.local-state/artifacts" --serve-artifacts --workers 2 > .local-state/mlflow.log 2>&1 &
mlflow_pid=$!
api_pid=""
cleanup() { kill "$mlflow_pid" ${api_pid:+"$api_pid"} 2>/dev/null || true; }
trap cleanup EXIT
wait_health() { for i in $(seq 1 60); do if curl -fs "$1" >/dev/null; then return; fi; sleep 1; done; echo "Service not ready: $1" >&2; return 1; }
wait_health "$MLFLOW_TRACKING_URI/health"
python -m src.train
uvicorn src.api:app --host 127.0.0.1 --port "$PORT" > .local-state/api.log 2>&1 &
api_pid=$!
wait_health "http://127.0.0.1:$PORT/health"
curl -fs "http://127.0.0.1:$PORT/health" > "$OUTPUT_DIR/api_health.json"
python -m src.replay --api "http://127.0.0.1:$PORT" --rate "${REPLAY_RATE:-0}"
python -m src.monitor --workers "${WORKERS:-3}" --html "${REPORT_HTML:-all}"
python -m pytest -q

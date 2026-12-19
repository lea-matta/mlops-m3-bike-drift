# M3 — Bike rental batch drift monitoring

ESIB MLOps, Fall 2026 — **Batch drift reports and the statistics trap**.

This reproducible CPU-only project trains a gradient boosting regressor, registers a champion in MLflow, serves predictions with FastAPI, replays hourly production chronologically, and generates Evidently weekly data drift reports for three reference strategies.

## Quick start (Docker Compose)

Prerequisites: Docker Desktop or Docker Engine with Compose v2 and sufficient disk space (~1 GB for expanded reports in addition to images). On Windows, open a terminal in this folder. No GPU or LLM is needed.

```bash
docker compose up -d --build api
docker compose ps -a
docker compose logs train
```

Open **http://localhost:5000** (MLflow UI) and **http://localhost:8000/docs** (FastAPI Swagger).
Check `GET /health` reports the registered, pinned model version.

```bash
docker compose --profile batch run --rm --no-deps replay
docker compose --profile batch run --rm --no-deps monitor
```

Open `reports/dashboard.html` in your browser after completion. To view the already-executed results without rerunning training, run `python scripts/extract_reports.py` from the project root, then open the dashboard. All 244 Evidently HTML reports are exported under `reports/generated/{fixed,rolling,seasonal}/`. The dashboard has direct evidence links and filters. The monitor uses the model version in the prediction log to recover its validation reference artifact from MLflow.

For a faster report run, replace the monitor command with:
```bash
docker compose --profile batch run --rm --no-deps monitor python -m src.monitor --workers 3 --html none
```
This still calculates every Evidently report, but skips individual HTML files. Use the default `--html all` for submission. Re-run the full replay before monitor if you changed or retrained the model.

```bash
docker compose down
```
Keeps the named MLflow volume. Only use `docker compose down -v` if you intentionally want to remove the local registry and stored model versions.

## Local alternative

Python 3.12, terminal, and curl. Run `python -m venv .venv`, activate the environment, then `pip install -r requirements.txt`. On Linux/macOS or Windows WSL:
```bash
bash scripts/run_local.sh
```
The script starts real MLflow and FastAPI processes, trains/registers, replays, generates reports and runs tests before shutting down the processes.
Use e.g. `MLFLOW_PORT=5055 API_PORT=8055 WORKERS=3 bash scripts/run_local.sh` if ports are occupied.

Replay supports `--rate` (rows/sec, 0 for unlimited), `--batch-size` (1–1000, default 168), and optional `--end` for short API-only demonstrations. A shortened replay is not sufficient for the full 2012 threshold comparison. Run a full replay for analysis.

Example single inference request:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"season":1,"mnth":2,"hr":8,"holiday":0,"weekday":2,"workingday":1,"weathersit":1,"temp":0.24,"atemp":0.28,"hum":0.6,"windspeed":0.1}'
```

## Architecture

```mermaid
flowchart LR
    D[UCI hourly dataset] --> T[Temporal train / validation]
    T --> M[MLflow registry @champion]
    M --> A[FastAPI inference pinned version]
    D --> R[Chronological replay]
    R --> A
    A --> L[Prediction + hourly label log]
    M --> V[Versioned validation reference]
    V --> W[Weekly Evidently monitor]
    D --> W
    L --> W
    W --> H[HTML reports and dashboard]
```

### Data and split

- Original 17,379 rows from UCI Bike Sharing Dataset; no external labeled data.
- 1,016 training rows: Jan 1–Feb 14, 2011 (inclusive).
- 321 chronological validation rows: Feb 15–Feb 28, 2011; fixed reference saved in the model's MLflow run.
- 16,042 production rows: Mar 1, 2011–Dec 31, 2012. All 96 seven-day windows are complete date windows; dataset naturally has missing individual hours.
- No shuffled split. Seed 42 for training and statistical subsamples.
- No leakage from `casual` and `registered` (they sum to target `cnt`); date/index and year also excluded from model inputs.
- API serves 11 numeric-calendar/weather features; real counts are joined only after prediction. The model is not retrained during production.

### Drift definitions

- Continuous columns: KS two-sample test, flag when p-value < 0.05. Store KS D separately.
- Categorical columns: Jensen–Shannon distance, flag at ≥ 0.10.
- Evidently alert when ≥ 50% of monitored columns flag. These are explicit baseline settings rather than version-dependent Evidently automatic defaults.
- MAE degradation: weekly MAE > 1.25 × validation MAE. This is a project-defined operational threshold, not a supplied grading rule; sensitivity results use additional multipliers.
- Fixed reference: February validation subset inside Jan–Feb development period.
- Rolling reference: actual observations in previous 28 days, strictly before the monitored week.
- Seasonal reference: same calendar interval in 2011, evaluated only on 2012 production weeks.
- Effect-size policy: each feature flags if KS D or JS distance ≥ candidate effect cutoff; aggregate flagged fraction compared with candidate share threshold. Tune on common January–June 2012 and evaluate frozen configurations on common July–December 2012 weeks. Always-alert control is included. All calibration weeks are degraded under the primary MAE definition, so no reliable specificity claim is possible.

## Actual executed results

| Metric | Value |
|---|---:|
| Validation MAE | 27.14 rentals/hour |
| Degradation cutoff | 33.93 rentals/hour |
| Production observations | 16,042 |
| Weekly windows | 96 |
| Evidently reports | 244 (96 fixed + 96 rolling + 52 seasonal) |
| Fixed-reference alerts | 85/96 |
| Fixed alerts with real degradation | 83/85 |
| Fixed false positives / false negatives | 2 / 9 |
| Production degraded weeks | 92/96 |

The tuned fixed-reference policy happens to alert every held-out week and has F1 0.980, identical to always-alert. Untuned fixed policy has precision 1.000, recall 0.960 and F1 0.980 (rounded). No meaningful advantage beyond the baseline can be claimed. Seasonal matching suppressed alarms but missed many periods with real error, because similar marginal inputs do not prove the learned relationship remains valid. For production, keep directly measuring MAE; use drift alerts as diagnostic context.

## Deliverables and evidence

- `src/`: data, training, inference, replay, monitoring, sensitivity and dashboard code.
- `compose.yaml`, `Dockerfile`, `requirements.txt`: portable stack.
- `data/`: original UCI dataset, license attribution and checksum.
- `reports/dashboard.html`: offline dashboard with weekly MAE, drift share, KS sensitivity, comparison and evidence links.
- `reports/weekly_summary.csv`: 244 evaluated comparisons and individual feature scores.
- `reports/policy_comparison.csv`, `threshold_grid_calibration.csv`, `sensitivity.csv`, `sample_size_trap.csv`: quantitative evidence.
- `reports/model_info.json`, `api_health.json`, `predictions.csv`, `validation_reference.csv`: training and replay evidence.
- `docs/M3-Report.pdf`: report answering the three project questions.
- `docs/DEMO.md`: live demonstration sequence and jury questions.
- `tests/`: reproducibility, boundary, no leakage, input validation and evidence checks.
- `reports/evidence/*.tar.xz` in the repository (three reference-specific archives), or `M3-Evidently-Reports.tar.xz` in the complete ZIP: contains all 244 original Evidently HTML reports. Run `python scripts/extract_reports.py` with Python 3.12 to restore every dashboard evidence link. In the ZIP, selected example reports are present before extraction as well.

Validation: actual MLflow training/registration, HTTP serving, full chronological API replay, 244 Evidently calculations + exports and 7 unit/evidence tests executed on CPU. The original execution host had no Docker engine, so the initial experiment used native services. Subsequent GitHub Actions runs verified the unit tests and Docker Compose configuration, and a full containerized integration run passed: build/start, chronological replay (16,042 predictions), all 244 Evidently weekly evaluations, and fresh-output assertions. See [unit-test CI](https://github.com/lea-matta/mlops-m3-bike-drift/actions/runs/50543431243) and [Docker integration CI](https://github.com/lea-matta/mlops-m3-bike-drift/actions/runs/50543431258). A local rehearsal on the presentation laptop is still recommended.

Source and attribution: see `data/ATTRIBUTION.md`. Project directions: ESIB MLOps project subjects, Part 2, pp. 6–8.

To rebuild the PDF report from the included results, run `pip install -r requirements-report.txt` and `python scripts/build_report.py`. Its layout and narrative describe this specific frozen experiment; update the numerical prose if changing the experiment.

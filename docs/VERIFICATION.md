# Verification record
- Original dataset downloaded from UCI; 17,379 rows verified; SHA-256 in data/SHA256SUMS.
- Native MLflow server started on CPU with SQLite registry; actual registered version 1 and champion alias; validation MAE 27.144278380175365.
- FastAPI returned ready with registry version/run ID; 16,042 rows replayed through the HTTP prediction endpoint in chronological order (no observed HTTP errors).
- 244 Evidently HTML reports actually exported: 96 fixed, 96 rolling, 52 seasonal. The complete report archive contains all 244.
- The entire pipeline was run again with HTML export disabled in a separate output folder; weekly scores/MAE, policy comparison, calibration grid, sensitivity, and sample-size experiment reproduced to numerical tolerance.
- 7 tests passed twice. Third-party Pydantic/NumPy deprecation warnings are non-failing.
- Dashboard structural validation: 5 Plotly graph definitions, 244 weekly rows/links, all embedded JavaScript parses. A local Chromium runtime was unavailable, so visual browser interaction was not independently tested here; open the dashboard in your browser during demo rehearsal.
- Report PDF: four pages generated and rendered, each visually inspected.
- Docker Compose YAML structure and dependency references inspected; Docker engine unavailable on execution host, so Docker build and container smoke test remain to be done on the target machine. Native execution tested the same service commands.

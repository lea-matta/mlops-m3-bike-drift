# Live demo — suggested 5–7 minutes

Before the jury: run the full pipeline, confirm the MLflow UI, open the interactive dashboard and keep the full Evidently archive extracted. Test ports and internet for Docker image build in advance. If no Docker engine is available, use the local script and then start MLflow and FastAPI again for the live endpoints.

## Timeline
1. **Problem (30 sec):** Bike rental demand changes with season and year. A static winter model is used; the problem is not maximizing accuracy but determining whether drift alerts indicate degradation.
2. **Model registry (45 sec):** Open MLflow at localhost:5000. Show experiment, validation MAE 27.14, registered model version, champion alias, and versioned reference artifact. Explain chronological validation and leakage exclusions.
3. **API (45 sec):** Open localhost:8000/docs; GET /health, then POST /predict with the README example. Show version, run ID and predicted rentals, and that the request excludes true rental count.
4. **Replay and monitoring (45 sec):** Explain hourly chronological input and label join after prediction. Run replay at configurable speed (choose batch size 1 and rate 10 for a short API-only example in a separate reports directory to avoid overwriting complete evidence). The weekly job generates three reference comparisons from historical data only.
5. **Dashboard (90 sec):** Open reports/dashboard.html. Show 85 fixed alerts, 83 true degraded weeks, 2 false alarms and 9 missed degradations. Inspect fixed 2011-03-08 (MAE below cutoff despite alert), then 2011-04-12 (MAE above cutoff despite no alert). Open the underlying Evidently HTML evidence.
6. **KS statistics trap (60 sec):** Explain D and p-value are not the same; repeated subsampling of the same validation and windspeed week changes rejection frequency from 6% to 43%. Bigger n means greater power even for the same shift. Time dependence and ties limit formal p-value interpretation.
7. **Decision (60 sec):** Show all three references and holdout. Seasonal reference is not always better; it suppresses alerts but can miss degradation. Tuned fixed alerts on all weeks and matches always-alert F1. Recommend outcome monitoring on MAE plus separate drift diagnosis; do not overclaim.

## Jury Q&A

- **Why not include casual/registered?** They sum to cnt and are unknown at inference time: direct label leakage.
- **Why no random train/test split?** Production data arrives chronologically; random sampling leaks future seasonal patterns into training.
- **Where is the fixed reference?** Validation observations collected inside February, saved as a run artifact linked to the champion model version. Rolling/seasonal are comparison references, not models.
- **Why no Prometheus or Grafana?** M3 explicitly replaces them with batch Evidently HTML monitoring.
- **Why can drift appear without degradation?** Changes to P(X) need not alter prediction error; e.g. shifts in month or weather can be tolerated by a model.
- **Why can degradation occur without detected input drift?** Input drift tests compare marginal feature distributions, not P(Y|X); a change in demand, interactions, or an underpowered test may hurt accuracy. Our data does not prove a specific causal concept drift mechanism.
- **What are KS D and p-value?** D is max absolute difference between empirical CDFs; p-value evaluates evidence against equal distributions under assumptions. It is not error magnitude or posterior probability of no drift.
- **Why not use KS for everything?** Many calendar categories are nominal or discrete. We use Jensen–Shannon distance for category proportions and KS on weather variables, while acknowledging ties and temporal dependence.
- **Why not treat every drift as an incident?** Feature-wise tests can false alarm; multiple comparisons and seasonal shifts inflate signals. Effect-size filtering and outcome monitoring contextualize them.
- **Which MAE threshold?** 33.93 = 1.25 × validation MAE (a stated engineering decision, not instructor mandated). We also compute sensitivities at 2×, 3× and 4×.
- **Why not say the tuned policy wins?** The holdout is heavily imbalanced and calibration has no healthy weeks at primary cutoff. Always-alert scores equally on F1, so specificity is not supported.
- **Can rolling reference hide gradual drift?** Yes, the reference follows the changing distribution and may normalize a persistent shift away from the training distribution.
- **How would you improve the production system?** Monitor direct MAE/SLOs with uncertainty and demand-normalized diagnostics; collect more healthy calibration weeks, include seasonal baselines, investigate drift causes and retrain on a controlled schedule only after validation. Avoid adding complexity solely for this assignment.

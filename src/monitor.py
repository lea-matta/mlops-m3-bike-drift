"""Weekly Evidently reports, effect-size monitoring and time-separated threshold selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import warnings
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import mean_absolute_error
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset
from .config import *
from .data import load_data, references, weeks

ALPHA = .05
CAT_CUTOFF = .1
DEFAULT_SHARE = .5
DEGRADATION_MULTIPLIER = 1.25
CALIBRATION_END = "2012-07-01"
EFFECT_CUTOFFS = (.10,.15,.20,.25,.30,.40,.50)
SHARE_CUTOFFS = (.15,.25,.35,.50,.65)

def cat_distance(a, b):
    categories = sorted(set(a.unique()) | set(b.unique()))
    pa = a.value_counts(normalize=True).reindex(categories, fill_value=0)
    pb = b.value_counts(normalize=True).reindex(categories, fill_value=0)
    return float(jensenshannon(pa, pb))

def scores(ref, cur):
    out = {}
    for col in NUMERIC:
        result = ks_2samp(ref[col], cur[col], method="auto")
        out[col] = {"effect": float(result.statistic), "p": float(result.pvalue), "flag": result.pvalue < ALPHA}
    for col in CATEGORICAL:
        score = cat_distance(ref[col], cur[col])
        out[col] = {"effect": score, "p": None, "flag": score >= CAT_CUTOFF}
    return out

def evaluate_job(task):
    start, end, cur, name, ref, outdir, baseline, version, mode = task
    mae = float(mean_absolute_error(cur[TARGET],cur.prediction))
    effects = scores(ref,cur)
    definition = DataDefinition(numerical_columns=NUMERIC, categorical_columns=CATEGORICAL)
    report = Report([DataDriftPreset(columns=FEATURES, num_method="ks", cat_method="jensenshannon",
        num_threshold=ALPHA, cat_threshold=CAT_CUTOFF, drift_share=DEFAULT_SHARE, include_tests=False)],
        metadata={"week_start":str(start.date()),"reference":name,"weekly_mae":str(round(mae,4)),
                  "model_version":version}).run(
        Dataset.from_pandas(cur[FEATURES],definition), Dataset.from_pandas(ref[FEATURES],definition))
    result = report.dict()["metrics"]
    aggregate = next(x["value"] for x in result if x["metric_id"].startswith("DriftedColumnsCount"))
    feature_metrics = {x["metric_id"].split("column=")[1].split(",")[0]:float(x["value"]) for x in result if x["metric_id"].startswith("ValueDrift")}
    # Ensure effect scores and report agree for continuous statistics (report's KS value is the p-value).
    for col in NUMERIC:
        if not np.isclose(feature_metrics[col],effects[col]["p"],rtol=1e-6,atol=1e-12):
            raise RuntimeError(f"Evidently/SciPy KS mismatch for {col}: {feature_metrics[col]} vs {effects[col]['p']}")
    path = Path(outdir)/name/f"{start.date()}.html"
    path.parent.mkdir(parents=True,exist_ok=True)
    if mode == "all" or (mode == "sample" and name == "fixed" and start.month in (3,7,11) and start.day <= 7):
        report.save_html(str(path))
    share = float(aggregate["share"])
    row = {"week":str(start.date()),"end_exclusive":str(end.date()),"reference":name,
        "reference_start":str(ref.timestamp.min()),"reference_end":str(ref.timestamp.max()),
        "reference_rows":len(ref),"rows":len(cur),"mae":mae,"baseline_mae":baseline,
        "degraded":bool(mae > baseline*DEGRADATION_MULTIPLIER),"evidently_drifted_count":int(aggregate["count"]),
        "evidently_drift_share":share,"evidently_alert":bool(share >= DEFAULT_SHARE),
        "html_report":f"generated/{name}/{start.date()}.html" if path.exists() else ""}
    for col in FEATURES:
        row[f"{col}_effect"] = effects[col]["effect"]
        row[f"{col}_evidently_score"] = feature_metrics[col]
        row[f"{col}_p"] = effects[col]["p"]
    return row

def confusion(y, alert):
    y=np.asarray(y,dtype=bool); a=np.asarray(alert,dtype=bool)
    tp=int((y&a).sum()); fp=int((~y&a).sum()); fn=int((y&~a).sum()); tn=int((~y&~a).sum())
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=precision,recall=recall,f1=f1,
                accuracy=(tp+tn)/len(y) if len(y) else 0., alert_rate=(tp+fp)/len(y) if len(y) else 0.)

def alert_policy(frame,effect,share):
    return (frame[[f"{col}_effect" for col in FEATURES]].ge(effect).mean(axis=1) >= share)

def compare_policies(frame):
    """Compare all refs on the same 2012 weeks, tune only before July, then freeze."""
    overlap = frame[frame.week >= "2012-01-01"].copy()
    # Restrict to weeks with all three reference strategies.
    common = overlap.groupby("week").reference.nunique()
    overlap = overlap[overlap.week.isin(common[common==3].index)]
    calibration = overlap[overlap.week < CALIBRATION_END]
    holdout = overlap[overlap.week >= CALIBRATION_END]
    records=[]
    grid=[]
    for reference in ["fixed","rolling","seasonal"]:
        cal=calibration[calibration.reference==reference]; test=holdout[holdout.reference==reference]
        if cal.empty or test.empty: continue
        candidates=[]
        for e in EFFECT_CUTOFFS:
            for s in SHARE_CUTOFFS:
                outcome=confusion(cal.degraded,alert_policy(cal,e,s))
                candidates.append((outcome["f1"],outcome["precision"],-outcome["alert_rate"],e,s))
                grid.append({"reference":reference,"effect_threshold":e,"share_threshold":s,**outcome})
        _,_,_, e,s = max(candidates)
        for name, subset in [("calibration",cal),("holdout",test)]:
            for policy, alerts in [("evidently",subset.evidently_alert),("tuned_effect",alert_policy(subset,e,s)),("always_alert",np.ones(len(subset),dtype=bool))]:
                records.append({"reference":reference,"period":name,"policy":policy,"weeks":len(subset),"effect_threshold":e if policy=="tuned_effect" else None,
                                "share_threshold":s if policy=="tuned_effect" else (DEFAULT_SHARE if policy=="evidently" else None),**confusion(subset.degraded,alerts)})
    pd.DataFrame(grid).to_csv(OUTPUT/"threshold_grid_calibration.csv",index=False)
    pd.DataFrame(records).to_csv(OUTPUT/"policy_comparison.csv",index=False)
    # Choose a configuration based solely on calibration, not holdout.
    tuned=[r for r in records if r["period"]=="calibration" and r["policy"]=="tuned_effect"]
    if tuned:
        winner=max(tuned,key=lambda r:(r["f1"],r["precision"],-r["alert_rate"]))
        (OUTPUT/"selected_policy.json").write_text(json.dumps(winner,indent=2))
        frame["selected_alert"]=False
        mask=frame.reference==winner["reference"]
        frame.loc[mask,"selected_alert"]=alert_policy(frame.loc[mask],winner["effect_threshold"],winner["share_threshold"])

def sample_size_trap(validation,predictions):
    """Predefine a moderate shift example; subsample WITHOUT replacement, repeated 100 times."""
    eligible=[]
    for s,e,cur in weeks(predictions):
        if s.year != 2011: continue
        for col in NUMERIC:
            ks=ks_2samp(validation[col],cur[col])
            if len(cur)>=144 and .10 <= ks.statistic <= .22:
                eligible.append((s,col,cur,ks.statistic,ks.pvalue))
    if not eligible:
        raise RuntimeError("No moderate-shift example available")
    # Choose closest to D=.15, not lowest p-value.
    s,col,cur,d,p=min(eligible,key=lambda item:abs(item[3]-.15))
    rng=np.random.default_rng(SEED)
    rows=[]
    for n in [24,48,72,96,120,144]:
        samples=[ks_2samp(rng.choice(validation[col].to_numpy(),size=n,replace=False),
                           rng.choice(cur[col].to_numpy(),size=n,replace=False)) for _ in range(100)]
        rows.append({"week":str(s.date()),"feature":col,"n_per_group":n,
                     "median_D":float(np.median([x.statistic for x in samples])),
                     "median_p":float(np.median([x.pvalue for x in samples])),
                     "rejection_rate":float(np.mean([x.pvalue<ALPHA for x in samples])),
                     "full_sample_D":float(d),"full_sample_p":float(p)})
    pd.DataFrame(rows).to_csv(OUTPUT/"sample_size_trap.csv",index=False)

def monitor(workers=3,mode="all"):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    df=load_data()
    pred=pd.read_csv(OUTPUT/"predictions.csv",parse_dates=["timestamp"])
    if pred.empty or not pred.timestamp.is_monotonic_increasing or pred.timestamp.duplicated().any():
        raise ValueError("Prediction log must be nonempty and strictly chronological")
    expected=df[df.timestamp.isin(pred.timestamp)]
    pd.testing.assert_frame_equal(pred[expected.columns].reset_index(drop=True),expected.reset_index(drop=True),check_dtype=False)
    if pred.run_id.nunique()!=1 or pred.model_version.nunique()!=1: raise ValueError("Mixed model versions")
    mlflow.set_tracking_uri(TRACKING_URI)
    run_id=pred.run_id.iloc[0]
    model_version=str(pred.model_version.iloc[0])
    client=MlflowClient()
    if client.get_model_version(MODEL_NAME,model_version).run_id != run_id:
        raise RuntimeError("Registry version/run mismatch")
    reference_file=mlflow.artifacts.download_artifacts(artifact_uri=f"runs:/{run_id}/reference/validation_reference.csv")
    validation=pd.read_csv(reference_file,parse_dates=["timestamp"])
    baseline=float(mean_absolute_error(validation[TARGET],validation.prediction))
    tasks=[]
    for start,end,cur in weeks(pred):
        for name,ref in references(df,validation,start,end):
            tasks.append((start,end,cur,name,ref,OUTPUT/"generated",baseline,model_version,mode))
    if workers==1:
        rows=[evaluate_job(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows=[]
            for index,row in enumerate(pool.map(evaluate_job,tasks),1):
                rows.append(row)
                if index % 12 == 0: print(f"Evidently reports evaluated: {index}/{len(tasks)}",flush=True)
    frame=pd.DataFrame(rows)
    compare_policies(frame)
    frame.to_csv(OUTPUT/"weekly_summary.csv",index=False)
    sample_size_trap(validation,pred)
    print(f"Evaluated {len(frame)} weekly/reference pairs.")
    from .sensitivity import build as sensitivity
    sensitivity()
    from .dashboard import build
    build()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--html",choices=["all","sample","none"],default="all")
    args=p.parse_args()
    monitor(args.workers,args.html)

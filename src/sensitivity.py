"""Sensitivity analysis for stricter MAE degradation definitions, never changing the primary rule."""
import pandas as pd
from .config import OUTPUT
from .monitor import confusion,alert_policy,EFFECT_CUTOFFS,SHARE_CUTOFFS,CALIBRATION_END
def build():
    df=pd.read_csv(OUTPUT/"weekly_summary.csv")
    rows=[]
    for multiplier in [1.25,2,3,4]:
        df["severe"]=df.mae > df.baseline_mae * multiplier
        for ref in ["fixed","rolling","seasonal"]:
            g=df[(df.reference==ref)&(df.week>="2012-01-01")]
            cal=g[g.week<CALIBRATION_END];test=g[g.week>=CALIBRATION_END]
            candidates=[]
            for e in EFFECT_CUTOFFS:
                for s in SHARE_CUTOFFS:
                    metrics=confusion(cal.severe,alert_policy(cal,e,s))
                    candidates.append((metrics["f1"],metrics["precision"],-metrics["alert_rate"],e,s))
            if not candidates or cal.empty or test.empty: continue
            _,_,_,e,s=max(candidates)
            for period,subset in [("calibration",cal),("holdout",test)]:
                for policy,alerts in [("default",subset.evidently_alert),("tuned_effect",alert_policy(subset,e,s)),("always_alert",[True]*len(subset))]:
                    rows.append({"multiplier":multiplier,"mae_cutoff":multiplier*subset.baseline_mae.iloc[0],"reference":ref,
                      "period":period,"policy":policy,"degraded_weeks":int(subset.severe.sum()),"weeks":len(subset),
                      "effect_threshold":e if policy=="tuned_effect" else None,"share_threshold":s if policy=="tuned_effect" else None,
                      **confusion(subset.severe,alerts)})
    pd.DataFrame(rows).to_csv(OUTPUT/"sensitivity.csv",index=False)
if __name__=="__main__": build()

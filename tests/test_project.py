import json
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from src.config import FEATURES, TARGET, OUTPUT
from src.data import load_data, split, weeks, references
from src.api import Features
from src.monitor import cat_distance, scores, confusion, alert_policy

def test_original_data_and_chronology():
    d=load_data(); t,v,p=split(d)
    assert len(d)==17379 and len(t)==1016 and len(v)==321 and len(p)==16042
    assert t.timestamp.max() < v.timestamp.min() <= v.timestamp.max() < p.timestamp.min()
    assert not set(["casual","registered","instant","yr","dteday",TARGET]) & set(FEATURES)
    assert d.timestamp.is_monotonic_increasing

def test_full_weeks_partition():
    _,_,p=split(load_data())
    w=list(weeks(p))
    assert len(w)==96 and sum(len(cur) for _,_,cur in w)==len(p)
    assert all((end-start)==pd.Timedelta(days=7) for start,end,_ in w)

def test_references_only_use_past_data():
    d=load_data();_,v,p=split(d)
    for start,end,cur in weeks(p):
        refs=dict(references(d,v,start,end))
        assert set(refs)==({"fixed","rolling","seasonal"} if start.year==2012 else {"fixed","rolling"})
        assert all(ref.timestamp.max()<start for ref in refs.values())
        assert refs["rolling"].timestamp.min()>=start-pd.Timedelta(days=28)
        assert refs["fixed"].equals(v)
        if "seasonal" in refs:
            assert refs["seasonal"].timestamp.min()>=start-pd.DateOffset(years=1)

def test_effect_size_identical_data_and_categories():
    a=pd.Series([0,0,1,1]);b=pd.Series([2,2,2,2])
    assert cat_distance(a,a)==pytest.approx(0)
    assert cat_distance(a,b)>0.8
    d=load_data().head(50)
    assert all(x["effect"]==pytest.approx(0) for x in scores(d,d).values())

def test_api_input_validation():
    row=load_data().iloc[0][FEATURES].to_dict()
    assert Features(**row).hr==0
    with pytest.raises(ValidationError): Features(**{**row,"hr":24})
    with pytest.raises(ValidationError): Features(**{**row,"hum":1.2})

def test_alert_confusion_and_aggregation():
    c=confusion([True,True,False,False],[True,False,True,False])
    assert (c["tp"],c["fp"],c["fn"],c["tn"])==(1,1,1,1)
    assert c["f1"]==pytest.approx(.5)
    x=pd.DataFrame([{f"{col}_effect":.5 if i<4 else .05 for i,col in enumerate(FEATURES)}])
    assert alert_policy(x,.3,.35).iloc[0]
    assert not alert_policy(x,.3,.5).iloc[0]

def test_generated_evidence_if_available():
    path=OUTPUT/"weekly_summary.csv"
    if not path.exists(): pytest.skip("Run training/replay/monitor to generate evidence")
    d=pd.read_csv(path)
    assert len(d)==244
    assert d.groupby("reference").size().to_dict()=={"fixed":96,"rolling":96,"seasonal":52}
    assert d.groupby("week").mae.nunique().max()==1
    assert d["evidently_drift_share"].between(0,1).all()
    assert (d["evidently_alert"]==(d["evidently_drift_share"]>=.5)).all()
    assert (d["degraded"]==(d.mae>1.25*d.baseline_mae)).all()
    a=pd.read_csv(OUTPUT/"sample_size_trap.csv")
    assert len(a)==6 and a.n_per_group.is_monotonic_increasing
    expected_paths = set(d.html_report.dropna())
    for path in (OUTPUT/"generated").glob("*/*.html"):
        assert path.relative_to(OUTPUT).as_posix() in expected_paths
        assert path.stat().st_size > 1000
    if len(list((OUTPUT/"generated").glob("*/*.html"))) == 244:
        assert len(expected_paths) == 244

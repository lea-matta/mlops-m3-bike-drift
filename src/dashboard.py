"""Offline, interactive Plotly dashboard with direct links to Evidently evidence."""
from pathlib import Path
import html
import json
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from .config import OUTPUT, FEATURES

COLORS={"fixed":"#eb9d38","rolling":"#4eb8b4","seasonal":"#8568db"}
LABELS={"fixed":"Fixed validation","rolling":"Rolling 4 weeks","seasonal":"Previous year"}
def style(fig,height=380):
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=55,r=20,t=40,b=45),
      font=dict(family="Arial",color="#25354b",size=12),paper_bgcolor="#fff",plot_bgcolor="#fff",
      legend=dict(orientation="h",yanchor="bottom",y=1.02,x=0),hovermode="x unified")
    return fig

def build():
    df=pd.read_csv(OUTPUT/"weekly_summary.csv")
    policies=pd.read_csv(OUTPUT/"policy_comparison.csv")
    trap=pd.read_csv(OUTPUT/"sample_size_trap.csv")
    selected=json.loads((OUTPUT/"selected_policy.json").read_text())
    fixed=df[df.reference=="fixed"]
    base=fixed.baseline_mae.iloc[0]
    threshold=base*1.25
    alerts=fixed[fixed.evidently_alert]
    tp=int(alerts.degraded.sum())
    time=go.Figure()
    time.add_trace(go.Scatter(x=fixed.week,y=fixed.mae,name="Weekly MAE",line=dict(color="#1b728c",width=2.5),mode="lines"))
    time.add_hline(y=threshold,line_dash="dash",line_color="#d65a58",annotation_text=f"Degradation threshold {threshold:.1f}")
    time.add_trace(go.Scatter(x=alerts.week,y=alerts.mae,name="Fixed-reference alert",mode="markers",marker=dict(color="#eea541",size=7,symbol="diamond")))
    time.update_yaxes(title="MAE (rentals/hour)")
    style(time,365)
    series=go.Figure()
    for name,g in df.groupby("reference",sort=False):
        series.add_trace(go.Scatter(x=g.week,y=g.evidently_drift_share*100,mode="lines+markers",name=LABELS[name],line=dict(color=COLORS[name],width=1.8),marker=dict(size=3)))
    series.add_hline(y=50,line_dash="dash",line_color="#a0a5b0",annotation_text="Default 50% share")
    series.update_yaxes(title="Drifted features (%)",range=[0,105])
    style(series,350)
    heat=go.Figure(go.Heatmap(x=fixed.week,y=FEATURES,z=fixed[[f"{x}_effect" for x in FEATURES]].to_numpy().T,zmin=0,zmax=1,colorscale="Teal",colorbar=dict(title="Effect")))
    heat.update_layout(hovermode="closest")
    style(heat,390)
    hold=policies[(policies.period=="holdout") & (policies.policy.isin(["evidently","tuned_effect","always_alert"]))]
    compare=go.Figure()
    for p,c in [("evidently","#8ba0b2"),("tuned_effect","#1b8d88"),("always_alert","#dda14a")]:
        g=hold[hold.policy==p]
        compare.add_trace(go.Bar(name={"evidently":"Default","tuned_effect":"Calibrated","always_alert":"Always alert"}[p],x=[LABELS[n] for n in g.reference],y=g.f1,marker_color=c,customdata=g[["tp","fp","fn","tn"]],hovertemplate="F1=%{y:.3f}<br>TP=%{customdata[0]} FP=%{customdata[1]}<br>FN=%{customdata[2]} TN=%{customdata[3]}<extra></extra>"))
    compare.update_layout(barmode="group");compare.update_yaxes(title="F1 for degradation",range=[0,1.05]);style(compare,330)
    trap_fig=make_subplots(specs=[[{"secondary_y":True}]])
    trap_fig.add_trace(go.Scatter(x=trap.n_per_group,y=trap.median_D,name="Median KS D",mode="lines+markers",line=dict(color="#148d95")),secondary_y=False)
    trap_fig.add_trace(go.Scatter(x=trap.n_per_group,y=trap.median_p,name="Median p-value",mode="lines+markers",line=dict(color="#d48c30")),secondary_y=True)
    trap_fig.add_trace(go.Scatter(x=trap.n_per_group,y=trap.rejection_rate,name="Rejection rate",mode="lines+markers",line=dict(color="#8568db")),secondary_y=True)
    trap_fig.update_xaxes(title="Observations per group");trap_fig.update_yaxes(title_text="KS D",secondary_y=False,range=[0,1]);trap_fig.update_yaxes(title_text="p-value / rejection fraction",secondary_y=True,range=[0,1])
    style(trap_fig,365)
    def plot(f, first=False):
        return f.to_html(full_html=False,include_plotlyjs=True if first else False,config={"displaylogo":False,"responsive":True})
    rows=[]
    for _,r in df.iterrows():
        link=html.escape(str(r.html_report),quote=True) if pd.notna(r.html_report) else ""
        rows.append(f'<tr data-ref="{r.reference}" data-alert="{int(r.evidently_alert)}"><td>{r.week}</td><td>{LABELS[r.reference]}</td><td>{r.rows}</td><td>{r.mae:.2f}</td><td>{100*r.evidently_drift_share:.1f}%</td><td class="{"warn" if r.evidently_alert else ""}">{"Alert" if r.evidently_alert else "OK"}</td><td>{"Yes" if r.degraded else "No"}</td><td>'+ (f'<a href="{link}">Open HTML</a>' if link else "Not exported")+"</td></tr>")
    held=hold[(hold.reference==selected["reference"]) & (hold.policy=="tuned_effect")].iloc[0]
    policy_rows="".join(f'<tr><td>{LABELS[r.reference]}</td><td>{r.policy.replace("_"," ")}</td><td>{r.tp}</td><td>{r.fp}</td><td>{r.fn}</td><td>{r.tn}</td><td>{r.precision:.3f}</td><td>{r.recall:.3f}</td><td>{r.f1:.3f}</td></tr>' for _,r in hold.iterrows())
    document=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>M3 • Bike rental monitoring</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f1f5f6;color:#24374a;font:15px/1.5 Arial,sans-serif}}header{{background:#153746;color:white;padding:28px max(22px,calc((100% - 1200px)/2))}}header p{{margin:0;color:#adc8d1}}h1{{font-size:32px;margin:4px 0}}h2{{font-size:20px;margin-bottom:4px}}main{{max-width:1240px;margin:auto;padding:22px}}.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.kpi,section{{background:white;border:1px solid #dae4e6;border-radius:12px;padding:18px}}.kpi small{{color:#617786}}.kpi strong{{display:block;font-size:29px;letter-spacing:-1px;color:#1d6575}}section{{margin:16px 0}}section p{{color:#526674;margin:3px 0 14px}}.two{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}.two section{{min-width:0;margin:0}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{text-align:left;padding:9px 8px;border-bottom:1px solid #e1e9ed;white-space:nowrap}}th{{position:sticky;top:0;background:#f1f6f7}}.scroll{{overflow:auto;max-height:480px}}.warn{{color:#a06009;font-weight:bold}}a{{color:#087d87}}label{{display:inline-block;margin:6px 12px 6px 0}}select,input{{padding:6px}}.callout{{background:#eaf7f6;padding:14px;border-radius:8px;border-left:4px solid #1b8d88}}footer{{font-size:12px;color:#5c727c;margin:20px 0}}@media(max-width:780px){{.kpis{{grid-template-columns:1fr 1fr}}.two{{grid-template-columns:1fr}}main{{padding:10px}}h1{{font-size:25px}}}}
</style></head><body><header><p>ESIB · MLOps · Project M3</p><h1>Bike rental drift monitoring</h1><p>Weekly batch evidence · January 2011–December 2012</p></header><main>
<div class="kpis"><div class="kpi"><small>Full production weeks</small><strong>{len(fixed)}</strong></div><div class="kpi"><small>Validation MAE</small><strong>{base:.2f}</strong></div><div class="kpi"><small>Fixed-reference alerts</small><strong>{len(alerts)} / {len(fixed)}</strong></div><div class="kpi"><small>Alerts with degradation</small><strong>{tp} / {len(alerts)}</strong></div></div>
<section><h2>Outcome monitoring</h2><p>Absolute prediction error by week. Degradation is defined as MAE &gt; 125% of validation MAE.</p>{plot(time,True)}</section>
<section><h2>How reference choice changes drift alarms</h2><p>Evidently baseline: KS p &lt; 0.05 for numerical features, Jensen–Shannon distance ≥ 0.1 for categorical features. A week alerts at ≥ 50% flagged features.</p>{plot(series)}</section>
<div class="two"><section><h2>Sample-size trap</h2><p>{html.escape(str(trap.feature.iloc[0]))}, week {trap.week.iloc[0]} · 100 repeated subsamples per size.</p>{plot(trap_fig)}</section><section><h2>Held-out policy comparison</h2><p>Common 2012 weeks, July onward; thresholds frozen from the first half.</p>{plot(compare)}</section></div>
<section><h2>Calibrated decision</h2><div class="callout"><b>Selected on calibration:</b> {LABELS[selected["reference"]]}, effect ≥ {selected["effect_threshold"]:.2f} and share ≥ {selected["share_threshold"]:.2f}. Holdout F1: {held.f1:.3f}, precision {held.precision:.3f}, recall {held.recall:.3f}. Compare the always-alert baseline before claiming superiority.</div><div class="scroll"><table><thead><tr><th>Reference</th><th>Policy</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>{policy_rows}</tbody></table></div></section>
<section><h2>Fixed-reference effect sizes</h2><p>KS D for continuous features; Jensen–Shannon distance for categorical features (both on a 0–1 scale).</p>{plot(heat)}</section>
<section><h2>Weekly evidence index</h2><label>Reference <select id="ref"><option value="">All</option><option value="fixed">Fixed</option><option value="rolling">Rolling</option><option value="seasonal">Seasonal</option></select></label><label><input type="checkbox" id="alerts"> Alerts only</label><div class="scroll"><table><thead><tr><th>Week start</th><th>Reference</th><th>n</th><th>MAE</th><th>Drift share</th><th>Flag</th><th>Degraded</th><th>Evidence</th></tr></thead><tbody id="records">{"".join(rows)}</tbody></table></div></section>
<footer>UCI Bike Sharing Dataset (H. Fanaee-T, 2013, CC BY 4.0). Results based on the frozen champion model. Any truncated final week is excluded from weekly scoring; all 96 weeks here are complete calendar windows. This is an educational simulation, not a deployed city service.</footer></main>
<script>const ref=document.getElementById('ref'), alerts=document.getElementById('alerts');function filter(){{document.querySelectorAll('#records tr').forEach(r=>r.hidden=(ref.value && r.dataset.ref!==ref.value)||(alerts.checked && r.dataset.alert!=='1'));}}ref.addEventListener('change',filter);alerts.addEventListener('change',filter);</script></body></html>"""
    (OUTPUT/"dashboard.html").write_text(document,encoding="utf-8")
    print("Dashboard built",OUTPUT/"dashboard.html")

if __name__=="__main__":
    build()

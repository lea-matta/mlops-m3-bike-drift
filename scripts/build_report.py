"""Generate the short submission report from the actual monitoring outputs."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.utils import ImageReader
import io
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"reports"
D=pd.read_csv(R/"weekly_summary.csv")
F=D[D.reference=="fixed"].copy()
F["date"]=pd.to_datetime(F.week)
C=pd.read_csv(R/"policy_comparison.csv")
S=pd.read_csv(R/"sample_size_trap.csv")
I=json.loads((R/"model_info.json").read_text())
P=json.loads((R/"selected_policy.json").read_text())
SE=pd.read_csv(R/"sensitivity.csv")
navy="#183D4B"; teal="#167C84"; grey="#526876"; orange="#DE9A42"; red="#B54C4D"; pale="#E8F3F3"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":navy,"xtick.color":grey,"ytick.color":grey,"axes.edgecolor":"#CAD6DA"})
def img(fig):
    b=io.BytesIO();fig.savefig(b,format="png",dpi=180,bbox_inches="tight",pad_inches=.1);plt.close(fig);b.seek(0);return ImageReader(b)
def mae_plot():
    fig,ax=plt.subplots(figsize=(8.5,2.8))
    ax.plot(F.date,F.mae,color=teal,lw=1.6,label="Weekly MAE")
    q=F[F.evidently_alert];ax.scatter(q.date,q.mae,color=orange,s=12,label="Fixed drift alert",zorder=3)
    ax.axhline(F.baseline_mae.iloc[0]*1.25,color=red,ls="--",label="Degradation threshold (33.93)")
    ax.set_ylabel("MAE (rentals/hour)");ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"));ax.grid(axis="y",alpha=.2);ax.legend(loc="upper left",ncol=3,fontsize=8,frameon=False);fig.tight_layout();return img(fig)
def drift_plot():
    fig,ax=plt.subplots(figsize=(8.5,2.7));colors={"fixed":orange,"rolling":teal,"seasonal":"#8067BB"}
    for ref,g in D.groupby("reference",sort=False):
        ax.plot(pd.to_datetime(g.week),g.evidently_drift_share*100,label=ref.capitalize(),lw=1.2,color=colors[ref])
    ax.axhline(50,ls="--",color=grey,lw=1,label="50% threshold");ax.set_ylabel("Drifted features (%)");ax.set_ylim(0,100);ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"));ax.grid(axis="y",alpha=.2);ax.legend(ncol=4,fontsize=8,frameon=False,loc="upper left");fig.tight_layout();return img(fig)
def trap_plot():
    fig,(a,b)=plt.subplots(1,2,figsize=(8.5,3.2))
    a.plot(S.n_per_group,S.median_D,"o-",color=teal,label="Median D");a.axhline(S.full_sample_D.iloc[0],color=grey,ls="--",label="Full sample D");a.set_ylim(0,.34);a.set_ylabel("KS D");a.set_xlabel("Sample size per group");a.legend(frameon=False,fontsize=8);a.grid(axis="y",alpha=.2)
    b.plot(S.n_per_group,S.median_p,"o-",color=orange,label="Median p");b.plot(S.n_per_group,S.rejection_rate,"s-",color="#8067BB",label="Rejection fraction");b.axhline(.05,color=red,ls="--",label="p = 0.05");b.set_ylim(0,.52);b.set_xlabel("Sample size per group");b.set_ylabel("Probability / fraction");b.legend(frameon=False,fontsize=8);b.grid(axis="y",alpha=.2);fig.tight_layout();return img(fig)
out=ROOT/"docs"/"M3-Report.pdf"
c=canvas.Canvas(str(out),pagesize=A4)
W,H=A4; M=43; CW=W-2*M
body=ParagraphStyle("body",fontName="Helvetica",fontSize=10.2,leading=14.2,textColor=HexColor(navy),spaceAfter=6)
small=ParagraphStyle("small",parent=body,fontSize=9,leading=12.5,textColor=HexColor(grey))
page=0
def para(txt,y,style=body,w=CW,x=M):
    p=Paragraph(txt,style);_,h=p.wrap(w,700);p.drawOn(c,x,y-h);return y-h-8
def header(kicker,title,sub):
    global page
    page+=1
    c.setFillColor(HexColor(navy));c.rect(0,H-125,W,125,fill=1,stroke=0)
    c.setFillColor(HexColor("#B6D8DD"));c.setFont("Helvetica-Bold",9);c.drawString(M,H-30,kicker.upper())
    c.setFillColor(white);c.setFont("Helvetica-Bold",26);c.drawString(M,H-64,title)
    c.setFont("Helvetica",11);c.drawString(M,H-88,sub)
    c.setStrokeColor(HexColor("#D4E1E4"));c.line(M,34,W-M,34);c.setFillColor(HexColor(grey));c.setFont("Helvetica",8);c.drawString(M,21,"ESIB  |  MLOps  |  Project M3  |  Fall 2026");c.drawRightString(W-M,21,f"{page} / 4")
    return H-147
def section(txt,y):
    c.setFont("Helvetica-Bold",13);c.setFillColor(HexColor(teal));c.drawString(M,y-13,txt);return y-21
def table(data,widths,y):
    t=Table(data,colWidths=widths)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),HexColor(navy)),("TEXTCOLOR",(0,0),(-1,0),white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTNAME",(0,1),(-1,-1),"Helvetica"),("FONTSIZE",(0,0),(-1,-1),9),("BOTTOMPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),7),("ROWBACKGROUNDS",(0,1),(-1,-1),[HexColor("#EFF5F5"),white]),("TEXTCOLOR",(0,1),(-1,-1),HexColor(navy)),("ALIGN",(1,0),(-1,-1),"RIGHT"),("LINEBELOW",(0,-1),(-1,-1),.5,HexColor("#C2D4D6"))]))
    _,h=t.wrap(CW,700);t.drawOn(c,M,y-h);return y-h-12
def picture(image,y,h):
    c.drawImage(image,M,y-h,width=CW,height=h,preserveAspectRatio=True,anchor="c");return y-h-8
def callout(text,y):
    p=Paragraph(text,body);_,h=p.wrap(CW-24,700)
    c.setFillColor(HexColor(pale));c.roundRect(M,y-h-18,CW,h+18,7,fill=1,stroke=0);p.drawOn(c,M+12,y-h-9);return y-h-29
def finish(y):
    assert y>45, f"Page {page} overflow at y={y}"
    c.showPage()
y=header("01 / system and data","Batch drift monitoring","A frozen bike-rental model, three references and one operational question")
y=para("The city forecasts hourly bike rentals to allocate bikes. The model is trained on winter 2011 data and then serves a chronological 22-month production simulation. Monitoring asks whether changes in the inputs actually coincide with poorer predictions.",y)
y=section("Reproducible design",y)
# architecture boxes
boxes=[("UCI data","17,379 rows"),("Train + registry","MLflow champion"),("FastAPI replay","16,042 predictions"),("Weekly monitor","244 HTML reports")]
bw=(CW-21)/4
for idx,(title,subtitle) in enumerate(boxes):
    x=M+idx*(bw+7);c.setFillColor(HexColor(pale));c.roundRect(x,y-51,bw,46,5,fill=1,stroke=0);c.setFillColor(HexColor(navy));c.setFont("Helvetica-Bold",10);c.drawCentredString(x+bw/2,y-22,title);c.setFont("Helvetica",8.5);c.drawCentredString(x+bw/2,y-36,subtitle)
y-=64
y=table([["Partition","Dates (inclusive)","Rows"],["Training","Jan 1 - Feb 14, 2011","1,016"],["Validation / fixed reference","Feb 15 - Feb 28, 2011","321"],["Production","Mar 1, 2011 - Dec 31, 2012","16,042"]],[CW*.41,CW*.40,CW*.19],y)
y=para("GradientBoostingRegressor (150 trees, depth 3, learning rate 0.05; seed 42). Input: 11 calendar and weather features. The target is hourly count; casual and registered counts are excluded because their sum is the target. Index, year and raw date are also excluded. Model version and reference are stored in MLflow; the API loads the champion alias and pins its resolved version.",y)
y=section("Metrics and assumptions",y)
y=para("<b>MAE = mean absolute prediction error</b> in rentals/hour. Validation MAE = 27.14. Define degradation as weekly MAE &gt; 1.25 × validation MAE = 33.93 (project-defined, with additional sensitivity thresholds). Continuous drift uses KS p &lt; 0.05; categorical drift uses Jensen-Shannon distance ≥ 0.10. Evidently alerts when ≥ 50% of features flag. These are explicit baseline settings.",y)
y=callout("<b>Execution evidence:</b> 16,042 observations replayed over the real API; 96 complete seven-day windows; 244 Evidently reports (96 fixed, 96 rolling, 52 seasonal); 7 tests passed.",y)
finish(y)
y=header("02 / report question 1","Does drift predict degradation?","85 fixed-reference alerts, 83 true degraded weeks")
y=picture(mae_plot(),y,165)
y=para("Figure 1. Weekly MAE with fixed-reference Evidently alarms. Dashed line = degradation cutoff. The model's winter baseline becomes increasingly unrepresentative as demand grows.",y,small)
y=section("Confusion matrix: fixed reference (96 weeks)",y)
y=table([["Evidently flag","Degradation","No degradation","Total"],["Alert","83","2","85"],["No alert","9","2","11"],["Total","92","4","96"]],[CW*.37,CW*.21,CW*.23,CW*.19],y)
y=para("Precision = 83/85 = 97.65%; recall = 83/92 = 90.22%. High precision reflects a dataset with very frequent degradation (92/96 weeks), not proof that the drift alarm is discriminative. There are only four negative weeks.",y)
y=table([["Evidence week","MAE","Drifted features","Interpretation"],["2011-03-08","29.16","6/11 (54.5%)","False alert"],["2011-04-12","55.57","5/11 (45.5%)","Missed degradation"]],[CW*.29,CW*.14,CW*.28,CW*.29],y)
y=para("Input drift tests compare marginal distributions P(X). Error also depends on the learned relation and the outcome P(Y|X). Drift may be harmless; a failure to detect marginal drift is not evidence of acceptable accuracy. Neither example identifies a causal type of drift on its own.",y)
y=callout("<b>Operational rule:</b> because hourly labels arrive at the end of each hour, use measured MAE as the degradation alarm and drift reports as diagnostic evidence rather than as automatic retraining triggers.",y)
finish(y)
y=header("03 / report question 2","The sample-size trap","Same underlying windspeed comparison, different sample sizes")
y=para("KS compares empirical CDFs. D = maximum absolute separation of the two empirical CDFs. The p-value measures evidence against equal distributions under the test assumptions; it does not measure practical harm or the probability that the null hypothesis is true.",y)
y=picture(trap_plot(),y,178)
y=para("Figure 2. Validation vs week 2011-08-16 (windspeed), 100 repeated random subsamples per group size without replacement; seed 42. The pair was chosen to have full-sample D closest to 0.15 among moderate shifts in 2011.",y,small)
y=table([["n/group","Median D","Median p","Rejection (% p < .05)"]]+[[str(int(r.n_per_group)),f"{r.median_D:.3f}",f"{r.median_p:.3f}",f"{100*r.rejection_rate:.0f}%"] for _,r in S.iterrows()],[CW*.21,CW*.23,CW*.23,CW*.33],y)
y=para("The full comparison gives D = 0.150 and p = 0.012. Increasing n from 24 to 144 raises rejection frequency from 6% to 43% although the source distributions are the same. D estimates stabilize near the actual effect while p-values shrink as power rises.",y)
y=callout("<b>Statistical nuance:</b> p-values are not literally useless; they address evidence rather than practical significance. Hourly observations are serially correlated and feature values have ties, so nominal p-values are descriptive here. Multiple feature tests also increase alarm noise. Inspect effect sizes and outcome metrics; use dependence-aware resampling for formal inference.",y)
finish(y)
y=header("04 / report question 3","Which policy should we choose?","Compare on identical 2012 weeks; calibrate first, evaluate second")
y=picture(drift_plot(),y,133)
y=para("Figure 3. Default drift share over time by reference. Fixed uses model validation; rolling uses the past 28 days; seasonal uses the same 7-day calendar interval one year before (2012 only).",y,small)
y=table([["Reference","Weeks","Alerts","TP","FP","FN"],["Fixed","96","85","83","2","9"],["Rolling","96","70","67","3","25"],["Seasonal","52","10","10","0","41"]],[CW*.30,CW*.14,CW*.14,CW*.14,CW*.14,CW*.14],y)
y=para("Select joint KS D / JS distance and drifted-share thresholds on the 26 common Jan-Jun 2012 weeks by F1 (tie: precision, fewer alerts), then freeze them for the 26 Jul-Dec weeks. The selected fixed policy uses effect ≥ 0.10 and share ≥ 0.35. All calibration weeks are degraded, so specificity cannot be estimated there.",y)
y=table([["Holdout policy","TP","FP","FN","TN","F1"],["Fixed default","24","0","1","1","0.9796"],["Fixed tuned","25","1","0","0","0.9804"],["Rolling tuned","23","1","2","0","0.9388"],["Seasonal tuned","25","1","0","0","0.9804"],["Always alert","25","1","0","0","0.9804"]],[CW*.36,CW*.125,CW*.125,CW*.125,CW*.125,CW*.14],y)
y=para("<b>Conclusion:</b> the calibrated fixed policy ties always-alert; do not claim superiority. Fixed default has better specificity and nearly identical F1. Seasonal reference can conceal real deterioration and rolling can normalize persistent change. Sensitivity at 2×, 3×, 4× validation MAE is in sensitivity.csv; under 4× the tuned fixed holdout F1 is 0.958 vs 0.939 always-alert, but still only 3 healthy weeks. Keep fixed monitoring plus direct MAE and investigate drift before retraining.",y)
y=para("<b>Sources:</b> ESIB MLOps project subjects, Part 2, pp. 6-8. Fanaee-T, H. (2013), Bike Sharing, UCI Machine Learning Repository, doi:10.24432/C5W894 (CC BY 4.0). Figures computed from the supplied project runs. Docker Compose is provided; actual MLflow/API execution used native Python processes because Docker was unavailable in the execution environment.",y,small)
finish(y);c.save()
print(out)

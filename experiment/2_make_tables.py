"""Builds the paper's main tables from results/final_runs."""
import json,glob,os,numpy as np,pandas as pd
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); M,SC=json.load(open(os.path.join(H,"jobs","methods.json")))
B=dict(loss="ce",mu=0.0,agg="mean",k_frac=1.0,bits=32,avg_last=0,central=False,root_only=False,warm=False)
N=dict(central="Centralized",root="Trusted sample only",fedavg="FedAvg",fedprox="FedProx",warmavg="FedAvg + warm start",fltrust="FLTrust",v1="Trimmed mean",p2="Proposed",p2dense="Proposed, full uploads")
def key(c):
    s={"none":"no attack","model_poison":"model poisoning","label_flip":"label flipping"}[c["attack"]]
    for m,o in M.items():
        b={**B,**{k:v for k,v in o.items() if k in B}}
        if all(c[k]==v for k,v in b.items()): return N[m],s
R=[]
for f in glob.glob(os.path.join(H,"results","final_runs","*.json")):
    r=json.load(open(f)); m,s=key(r["cfg"]); R.append(dict(dataset=r["cfg"]["ds"],method=m,scenario=s,seed=r["cfg"]["seed"],**{k:r[k] for k in ("f1","fpr","dr","fpr_cal","dr_cal","up")}))
R=pd.DataFrame(R); print(len(R),"runs"); g=R.groupby(["dataset","method","scenario"])
T=g.f1.agg(["mean","std"]).round(3); T["false alarms %"]=(100*g.fpr.mean()).round(1); T["false alarms tuned %"]=(100*g.fpr_cal.mean()).round(1); T["detected tuned %"]=(100*g.dr_cal.mean()).round(1)
print(T.to_string()); T.to_csv(os.path.join(H,"results","summary_table.csv"))
q=lambda d,m,s:R[(R.dataset==d)&(R.method==m)&(R.scenario==s)].sort_values("seed").f1.to_numpy()
for d in ("iot","iomt"):
    a,p,c=(q(d,m,"no attack") for m in ("FedAvg","Proposed","Centralized"))
    print(f"\n{d}: gap closed {100*(p.mean()-a.mean())/(c.mean()-a.mean()):.1f}%; drop under poisoning {100*(p-q(d,'Proposed','model poisoning')).mean():.1f}, under flipping {100*(p-q(d,'Proposed','label flipping')).mean():.1f} points; cost of small uploads {100*(q(d,'Proposed, full uploads','no attack')-p).mean():.1f} points; Wilcoxon p against FedAvg {stats.wilcoxon(p-a).pvalue:.4f}")

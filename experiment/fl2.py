"""Second-generation federated IDS experiments (extends fl-ids-cic-iot2023-lite, Nisar Ali, MIT)."""
import os, sys, json, time, math, hashlib
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__)); C=os.environ.get("FLIDS_DATA",os.path.join(HERE,"data"))
sys.path.insert(0,HERE)
from fl_ids.model import CNN1D, get_vec, set_vec
from fl_ids.codec import encode_update, decode_update
from fl_ids.core import flip_labels, pick_attackers, class_balanced_weights
from fl_ids.data import dirichlet_partition
torch.set_num_threads(1)
META={"window_id","capture","piece","src","label_capture","label","attack_packet_share","split","sample_weight","minute","chain_id","chain_age_s","release"}
def coarse(l):
    u=str(l).upper().replace(" ","_").replace("-","_")
    if u.startswith("BENIGN"): return "Benign"
    if "MQTT" in u: return "MQTT"
    if "DDOS" in u: return "DDoS"
    if "DOS" in u: return "DoS"
    if "MIRAI" in u: return "Mirai"
    if "RECON" in u or "VULN" in u or "SCAN" in u or "SWEEP" in u: return "Recon"
    if "SPOOF" in u or "MITM" in u: return "Spoofing"
    if "BRUTE" in u: return "BruteForce"
    return "Web"
def make_npz(ds, cap_tr=6000, cap_te=3000, original=False):
    """Official time-blocked split; gap windows dropped; exact duplicates (features+class) dropped; per-class caps."""
    d=pd.read_pickle(f"{C}/{ds}_win.pkl"); d=d[d.split.isin(["train","test"])].copy(); d["cls"]=(d.label_capture if original else d.label).map(coarse); d["true"]=d.label.map(coarse)
    fe=[c for c in d.columns if c not in META and c not in ("cls","true")]
    d[fe]=d[fe].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    raw=pd.crosstab(d.cls,d.split)
    d=d.drop_duplicates(fe+["cls"])
    tr_keys=set(pd.util.hash_pandas_object(d.loc[d.split=="train",fe],index=False))
    te=d[d.split=="test"]; te=te[~pd.util.hash_pandas_object(te[fe],index=False).isin(tr_keys).to_numpy()]
    tr=d[d.split=="train"]
    n=tr.cls.value_counts(); m=te.cls.value_counts()
    classes=sorted(c for c in n.index if n[c]>=40 and m.get(c,0)>=20)
    f=lambda q,cap: pd.concat([g.sample(min(len(g),cap),random_state=0) for c,g in q.groupby("cls") if c in classes])
    tr,te=f(tr,cap_tr),f(te,cap_te)
    med=tr[fe].median(); mu=tr[fe].fillna(med).mean(); sd=tr[fe].fillna(med).std(); keep=[c for c in fe if sd[c]>1e-8]
    sc=lambda q: ((q[keep].fillna(med[keep])-mu[keep])/sd[keep]).clip(-10,10).to_numpy(np.float32)
    ix={c:i for i,c in enumerate(classes)}
    np.savez(f"{C}/{ds}{'_orig' if original else ''}.npz",tb=(te.true=="Benign").to_numpy(),X=sc(tr),y=tr.cls.map(ix).to_numpy(np.int64),Xt=sc(te),yt=te.cls.map(ix).to_numpy(np.int64),classes=np.array(classes),feats=np.array(keep))
    return raw,tr.cls.value_counts(),te.cls.value_counts(),keep
D=dict(ds="iot",seed=0,K=20,m=6,rounds=100,epochs=2,bs=128,lr=0.02,alpha=0.1,loss="ce",mu=0.0,agg="mean",rho=0.1,k_frac=1.0,bits=32,attack="none",share=0.0,scale=5.0,avg_last=0,central=False,root=50,root_only=False,warm=False)
_c={}
def data(ds,seed):
    if ds not in _c: _c[ds]=dict(np.load(f"{C}/{ds}.npz",allow_pickle=False))
    z=_c[ds]; r=np.random.default_rng(7000+seed); y=z["y"]
    va=np.concatenate([r.permutation(np.where(y==c)[0])[:max(5,int(.125*(y==c).sum()))] for c in np.unique(y)])
    t=np.ones(len(y),bool); t[va]=False
    return z["X"][t],y[t],z["X"][va],y[va],z["Xt"],z["yt"],[str(c) for c in z["classes"]]
def local(model,g,X,y,nC,c,seed,epochs=None):
    set_vec(model,g); model.train(); n=len(y); gen=torch.Generator().manual_seed(seed)
    Xt,yt=torch.from_numpy(X),torch.from_numpy(y); w=class_balanced_weights(y,nC,0.999) if c["loss"]=="cb" else None
    lp=None
    if c["loss"]=="logit":
        cnt=np.bincount(y,minlength=nC).astype(np.float64); lp=torch.tensor(np.where(cnt>0,np.log(np.maximum(cnt,1)/n),-1e4),dtype=torch.float32)
    ps=list(model.parameters()); g0=[p.detach().clone() for p in ps]; buf=[torch.zeros_like(p) for p in ps]
    for _ in range(epochs or c["epochs"]):
        pm=torch.randperm(n,generator=gen)
        for s in range(0,n,c["bs"]):
            b=pm[s:s+c["bs"]]; o=model(Xt[b])
            if lp is not None: o=o+lp
            l=F.cross_entropy(o,yt[b],reduction="none"); l=(l*w[yt[b]]).mean() if w is not None else l.mean()
            gr=torch.autograd.grad(l,ps)
            with torch.no_grad():
                for p,q,v,d in zip(ps,g0,buf,gr):
                    if c["mu"]>0: d=d+c["mu"]*(p-q)
                    v.mul_(0.9).add_(d); p.sub_(v,alpha=c["lr"])
    return get_vec(model)-g
def rootset(Xv,yv,n):
    ix=np.concatenate([np.where(yv==k)[0][:n] for k in np.unique(yv)]); y=yv[ix]; w=1/np.bincount(y)[y]; return Xv[ix],y,torch.tensor(w/w.sum(),dtype=torch.float32)
@torch.no_grad()
def rloss(model,g,R):
    set_vec(model,g); model.eval(); v=float((F.cross_entropy(model(torch.from_numpy(R[0])),torch.from_numpy(R[1]),reduction="none")*R[2]).sum()); return v if np.isfinite(v) else 1e9
def agg_root(Ds,ws,c,model,g,R,t):
    A=np.stack(Ds); w=np.array(ws,float)
    if c["agg"]=="fltrust":   # Cao et al. 2021: cosine trust score against the server's own update, norm-matched
        d=local(model,g,R[0],R[1],int(R[1].max())+1,{**c,"loss":"ce","mu":0.0,"bs":32},t); nd=np.linalg.norm(d); na=np.linalg.norm(A,axis=1)+1e-12
        ts=np.maximum(A@d/(na*nd+1e-12),0); return d if ts.sum()==0 else ((ts/na*nd)[:,None]*A).sum(0).astype(np.float32)/ts.sum()
    S=list(range(len(A)))     # "loo": drop, one at a time, the update whose removal lowers the root loss most
    mean=lambda S:(A[S]*(w[S]/w[S].sum())[:,None]).sum(0).astype(np.float32)
    cur=rloss(model,g+mean(S),R)
    while len(S)>1:
        L=[rloss(model,g+mean([j for j in S if j!=i]),R) for i in S]; b=int(np.argmin(L))
        if L[b]<cur*(1-c["rho"]): cur=L[b]; S.pop(b)
        else: break
    return mean(S)
def agg(Ds,ws,c):
    A=np.stack(Ds); a=c["agg"]; m=len(A)
    if a=="mean": w=np.array(ws,float); return (A*(w/w.sum())[:,None]).sum(0).astype(np.float32)
    if a=="krum":
        f=max(1,int(math.ceil(c["rho"]*m))); G=((A[:,None]-A[None])**2).sum(-1); np.fill_diagonal(G,np.inf)
        s=np.sort(G,1)[:,:max(1,m-f-2)].sum(1); return A[np.argsort(s)[:m-f]].mean(0)
    if a=="median": return np.median(A,0).astype(np.float32)
    nr=np.linalg.norm(A,axis=1); A=A*np.minimum(1,np.median(nr)/np.maximum(nr,1e-12))[:,None]
    if a=="clip": return A.mean(0)
    k=min(int(math.ceil(c["rho"]*m)),(m-1)//2); S=np.sort(A,0); return S[k:m-k].mean(0).astype(np.float32)
@torch.no_grad()
def proba(model,X): model.eval(); return torch.cat([torch.softmax(model(torch.from_numpy(X[s:s+8192])),1) for s in range(0,len(X),8192)]).numpy()
def mf1(y,p,nC):
    cm=np.bincount(y*nC+p,minlength=nC*nC).reshape(nC,nC); tp=np.diag(cm); d=cm.sum(0)+cm.sum(1); return float((2*tp/np.maximum(d,1)).mean()),cm
def rid(c): return hashlib.md5(json.dumps(c,sort_keys=True).encode()).hexdigest()[:14]
def run(cfg,out=None):
    c={**D,**cfg}; p=f"{out}/{rid(c)}.json" if out else None
    if p and os.path.exists(p): return json.load(open(p))
    t0=time.time(); X,y,Xv,yv,Xt,yt,cl=data(c["ds"],c["seed"]); nC=len(cl); ben=cl.index("Benign")
    torch.manual_seed(c["seed"]); model=CNN1D(X.shape[1],nC); g=get_vec(model); curve=[]; up=0
    if c["central"]:
        if c["root_only"]: q=rootset(Xv,yv,c["root"]); X,y=q[0],q[1]; c["bs"]=32
        E=int(round(c["rounds"]*c["m"]/c["K"]*c["epochs"])); g=g+local(model,g,X,y,nC,c,c["seed"],epochs=E)
    else:
        r=np.random.default_rng(c["seed"]); parts=dirichlet_partition(y,c["K"],c["alpha"],r)
        att=pick_attackers(c["K"],c["share"],c["seed"]) if c["attack"]!="none" else set()
        Xc=[X[q] for q in parts]; yc=[y[q] for q in parts]
        if c["attack"]=="label_flip":
            for k in att: yc[k]=flip_labels(yc[k],ben,nC)
        RS=rootset(Xv,yv,c["root"])
        if c["warm"]: g=g+local(model,g,RS[0],RS[1],nC,{**c,"loss":"ce","mu":0.0,"bs":32},c["seed"],epochs=180); g_w=g.copy()
        res=[None]*c["K"]; acc=None; na=0
        for t in range(1,c["rounds"]+1):
            Ds,ws=[],[]
            for k in r.choice(c["K"],c["m"],replace=False):
                k=int(k); d=local(model,g,Xc[k],yc[k],nC,c,c["seed"]*1000+t*31+k)
                if c["attack"]=="model_poison" and k in att: d=(-c["scale"]*d).astype(np.float32)
                pl,res[k],nb=encode_update(d,res[k],c["k_frac"],c["bits"]); up+=nb; Ds.append(decode_update(pl)); ws.append(len(yc[k]))
            g=g+(agg_root(Ds,ws,c,model,g,RS,c["seed"]*1000+t) if c["agg"] in("loo","fltrust") else agg(Ds,ws,c))
            if not np.isfinite(g).all(): g=np.nan_to_num(g,nan=0,posinf=0,neginf=0)
            if c["avg_last"] and t>c["rounds"]-c["avg_last"]: acc=g.astype(np.float64) if acc is None else acc+g; na+=1
            if t%10==0: set_vec(model,g); curve.append([t,mf1(yv,proba(model,Xv).argmax(1),nC)[0],mf1(yt,proba(model,Xt).argmax(1),nC)[0]])
        if na: g=(acc/na).astype(np.float32)
    nr_=np.ones(len(yv),bool)
    for k in np.unique(yv): nr_[np.where(yv==k)[0][:c["root"]]]=False
    Xv,yv=Xv[nr_],yv[nr_]
    set_vec(model,g); Pv,Pt=proba(model,Xv),proba(model,Xt); f,cm=mf1(yt,Pt.argmax(1),nC); fv=mf1(yv,Pv.argmax(1),nC)[0]
    sb=lambda P:1-P[:,ben]; th=float(np.quantile(sb(Pv)[yv==ben],0.95)); al=sb(Pt)>th; b=yt==ben
    pr=Pt.argmax(1); R=dict(cfg=c,f1=f,val_f1=fv,cm=cm.tolist(),classes=cl,curve=curve,up=up/max(1,c["rounds"]*c["m"]),
      fpr=float((pr[b]!=ben).mean()),dr=float((pr[~b]!=ben).mean()),fpr_cal=float(al[b].mean()),dr_cal=float(al[~b].mean()),P=len(g),wall=time.time()-t0)
    tb=_c[c["ds"]].get("tb")
    if tb is not None: R["fpr_true"]=float((pr[tb]!=ben).mean()); R["dr_true"]=float((pr[~tb]!=ben).mean()); R["wrong_label_share"]=float(tb[~b].mean())
    if p: json.dump(R,open(p+".t","w")); os.replace(p+".t",p)
    return R

"""Repeats two final runs from scratch and compares them with the saved results (about 1-2 minutes)."""
import json,os,glob
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import fl2
H=os.path.dirname(os.path.abspath(__file__)); M,SC=json.load(open(os.path.join(H,"jobs","methods.json")))
if __name__=="__main__":
    for name,cfg in [("Proposed, model poisoning, seed 0",dict(ds="iomt",seed=0,**M["p2"],**SC["poison"])),("FedAvg, no attack, seed 0",dict(ds="iomt",seed=0,**M["fedavg"]))]:
        old=json.load(open(os.path.join(H,"results","final_runs",fl2.rid({**fl2.D,**cfg})+".json")))["f1"]; new=fl2.run(cfg)["f1"]
        print(f"{name}: saved {old:.4f}, repeated {new:.4f} ->","SAME" if abs(old-new)<1e-6 else "close" if abs(old-new)<.03 else "DIFFERENT")

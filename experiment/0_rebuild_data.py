"""OPTIONAL. Rebuilds data/*.npz from the public IoT-PRISM release (Zenodo 24382005). Reads only the small
window files (about 45 MB) out of the large archives. The ready-made data files are already in data/."""
import urllib.request,json,io,zipfile,os,pandas as pd
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import fl2
H={"User-Agent":"Mozilla/5.0"}
def req(u,**h): return urllib.request.urlopen(urllib.request.Request(u,headers={**H,**h}),timeout=180).read()
class R(io.RawIOBase):
    def __init__(s,u,n): s.u,s.n,s.p=u,n,0
    def seekable(s): return True
    def readable(s): return True
    def seek(s,o,w=0): s.p={0:o,1:s.p+o,2:s.n+o}[w]; return s.p
    def tell(s): return s.p
    def readinto(s,b):
        if s.p>=s.n: return 0
        d=req(s.u,Range=f"bytes={s.p}-{min(s.n,s.p+len(b))-1}"); b[:len(d)]=d; s.p+=len(d); return len(d)
if __name__=="__main__":
    L={f["key"]:(f["links"]["self"],f["size"]) for f in json.loads(req("https://zenodo.org/api/records/24382005"))["files"]}
    for k,ds in (("ciciomt2024_v13.zip","iomt"),("ciciot2023_v13.zip","iot")):
        z=zipfile.ZipFile(io.BufferedReader(R(*L[k]),1<<20)); il=[i for i in z.infolist() if ".windows" in i.filename]; fr=[]
        for n,i in enumerate(il,1):
            d=pd.read_csv(io.BytesIO(z.read(i)),compression="gzip",low_memory=False); d["src"]=i.filename.split("/")[-1]; fr.append(d)
            if n%25==0: print(ds,n,"/",len(il),flush=True)
        pd.concat(fr,ignore_index=True).to_pickle(os.path.join(fl2.C,ds+"_win.pkl"))
    fl2.make_npz("iomt"); fl2.make_npz("iot",cap_tr=3000); fl2.make_npz("iot",cap_tr=3000,original=True); print("data ready")

"""Run a job list. Finished runs are skipped, so it can be stopped and restarted.
python sweep2.py jobs/final_jobs.json results/final_runs [number_of_processes]"""
import sys,json,os,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import fl2, multiprocessing as mp
def f(a):
    try: return fl2.run(*a)["f1"]
    except Exception as e: return repr(e)
if __name__=="__main__":
    jobs=json.load(open(sys.argv[1])); out=sys.argv[2]; n=int(sys.argv[3]) if len(sys.argv)>3 else 2; os.makedirs(out,exist_ok=True); t=time.time()
    with mp.get_context("spawn").Pool(n) as p:
        for i,r in enumerate(p.imap_unordered(f,[(j,out) for j in jobs]),1):
            if isinstance(r,str) or i%10==0 or i==len(jobs): print(f"{i}/{len(jobs)} done, last result {r}, {time.time()-t:.0f} s",flush=True)

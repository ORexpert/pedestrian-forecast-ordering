from glob import glob
import pandas as pd,json,sys
def tab(t):
    ds=['Temporal','Site','DUT','VRU','MoFlow','PCCSNet']
    qq={}
    for d in ds:
        files=glob(f'results/{t}_{d}_*.json')
        if not files:continue
        q=pd.concat([pd.DataFrame(json.load(open(f))).T for f in files]).groupby(level=0).mean()
        qq[d]=q
    r=pd.concat([v[0].rename(k) for k,v in qq.items()]+[v[2].rename(k+'F')for k,v in list(qq.items())[:2]],axis=1)
    print(r.round(3).to_string())
if __name__=='__main__':tab(sys.argv[1])

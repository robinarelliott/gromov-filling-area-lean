"""Diagnose shallow 48-word parity exceptions by counting every compatible 96-word."""
from types import SimpleNamespace
from functools import lru_cache
import numpy as np,argparse
from fixed24 import D,P
from nested24 import precise
import level96,replay96
from phase_gaps import scalar,matrix
def count(r,depth=3):
    r=np.array(r,int);n=len(r);b=2*n;rr=np.r_[r,n-1-r[0]];total=np.eye(2,dtype=object)
    for a,t in zip(rr,rr[1:]):
        x=2*a+np.arange(2)[:,None];y=2*t+np.arange(2)
        lo=np.maximum(np.maximum(x,y)-1,depth);hi=np.minimum(np.minimum(x,y)+1,b-1-depth)
        f=np.maximum(0,1+hi-lo);f*=((x>=depth)&(x<b-depth)&(y>=depth)&(y<b-depth))
        total=total@f
    return int(total[0,1])+int(total[1,0])
def go(o):
    m=level96.Model(SimpleNamespace(output='correct96'));b,w,k=replay96.reconstruct(m,replay96.export(m,np.load(m.folder/o.scan)['x']))
    ix=[]
    for p in (m.folder/'hard1.npy',m.folder/'stress-latest1.npy',m.folder/'exact/difficult1.npy'):
        if p.exists():ix.extend(np.load(p))
    ix=np.unique(np.r_[ix,m.starts[1][:-1],np.arange(15)]).astype(int);tab=(w/P,k/P);out=[]
    for j,r in zip(ix,m.extract(1,ix)):
        upper=precise(tab,r,.002)[0].sum()/2;out.append((upper,int(j),count(r)))
    rng=np.random.default_rng(371);print('upper, feasible lower, coarse index, full completion count',flush=True)
    for ub,j,c in sorted(out,reverse=True)[:18]:
        r=m.extract(1,np.array([j]))[0];v=scalar(matrix(tab,r),rng,12);print(round(ub,4),round(v,4),j,c,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scan');go(p.parse_args())

"""Independent neighboring-profile separation at 96-pair candidates."""
import argparse,json,time
from pathlib import Path
from math import pi
import numpy as np
import level96 as f
from replay96 import reconstruct,export
from fixed24 import D,P,action
from stress48 import canon,neighbors,storeids
from sphere_bundle import sphere
from nested24 import precise
class Lookup:
    def __init__(self,m,t):
        self.m=m;self.t=t;self.n=48 if t else 96
        self.roots=[1,2] if t else list(range(len(m.pools[t])))
        self.sizes=m.starts[t]
        self.small={h:{r.tobytes():i for i,r in enumerate(m.pools[t][h])} for h,root in enumerate(self.roots) if root<=1}
    def id(self,row):
        r=canon(row);root=int(r[0]);h=self.roots.index(root);pool=self.m.pools[self.t][h]
        if root==3 and not self.t:
            p=np.r_[r,95-r];p=np.where(np.minimum(p,95-p)<=3,p,2*(p//2)).astype(np.uint8)
            key=min(p[(i+s*np.arange(96))%192].tobytes() for i in np.flatnonzero(p==3) for s in (-1,1))
        else:key=r.tobytes()
        if h in self.small:i=self.small[h][key]
        else:
            a=pool.view('V'+str(self.n)).reshape(-1);i=int(np.searchsorted(a,np.void(key)));assert i<len(a) and bytes(a[i])==key
        return i+self.sizes[h]
def lift(r):
    if len(r)!=96 or r[0]!=3:return r
    lo=r.astype(int);hi=lo.copy();hi[np.minimum(lo,95-lo)>3]+=1
    a=b=92
    for j in reversed(range(96)):
        lo[j]=max(a-1,lo[j]);hi[j]=min(b+1,hi[j]);a,b=lo[j],hi[j];assert a<=b
    out=np.empty(96,np.uint8);out[0]=3
    for j in range(1,96):out[j]=max(int(out[j-1])-1,lo[j])
    return out
def go(m):
    rng=np.random.default_rng(6647);lks=[Lookup(m,t) for t in (0,1)];banks=[set(),set()];step=0
    for t,lk in enumerate(lks):
        sp=sphere(lk.n,lk.n)[0]
        for row in np.unique(sp,axis=0):
            dep=int(min(row.min(),lk.n-1-row.max()))
            if dep in lk.roots:banks[t].add(lk.id(row))
    while time.time()<1796045240 and not (m.folder/'stop').exists():
        candidates=sorted(m.folder.glob('scan-*.npz'),key=lambda p:p.stat().st_mtime,reverse=True)
        if not candidates:time.sleep(12);continue
        p=candidates[0] if step%2==0 else max(candidates[:15],key=lambda q:float(np.load(q)['estimate']))
        with np.load(p) as z:x=z['x']
        doc=export(m,x);ints=reconstruct(m,doc);tabs=tuple(v/P for v in ints);high=float(m.budget)
        for t,lk in enumerate(lks):
            bank=banks[t];hp=m.folder/f'hard{t}.npy'
            if hp.exists():bank.update(np.load(hp))
            parts=[np.array(sorted(bank),int)]
            for h,size in enumerate(np.diff(m.starts[t])):parts.append(m.starts[t][h]+rng.integers(size,size=min(6500,size)))
            ids=np.unique(np.concatenate(parts));rr=m.extract(t,ids);v=m.scan(t,tabs,rr,12,False)[0]
            candidates=ids[np.argsort(v)[-22:]];seeds=np.asarray([lift(r) for r in m.extract(t,candidates)])
            for it in range(3):
                rr=np.unique(np.vstack([seeds,*[neighbors(r) for r in seeds]]),axis=0)
                v=m.scan(t,tabs,rr,15,False)[0];top=np.argsort(v)[-45:];v=m.scan(t,tabs,rr[top],80,False)[0]
                seeds=rr[top[np.argsort(v)[-16:]]];bank.update(lk.id(r) for r in seeds)
            ids=np.array(sorted(bank),int);r=m.extract(t,ids);val=m.scan(t,tabs,r,80,False)[0];ii=np.argsort(val)[-48:]
            storeids(m.folder/f'stress-latest{t}.npy',ids[ii],'-tmp')
            prev=np.load(hp) if hp.exists() else np.empty(0,int);storeids(hp,np.union1d(prev,ids[ii]),'-stress')
            if len(bank)>1200:banks[t]=set(ids[np.argsort(val)[-900:]])
            tab=(tabs[0],np.zeros_like(tabs[0])) if not t else tabs[1:]
            high=max(high,max(precise(tab,r[j],.002)[0].sum()/(2 if t else 4) for j in ii[-8:]))
        print(p.name,'stress estimate',float(action(ints[0])/2)*pi*pi/high,'norm',high,flush=True);step+=1
if __name__=='__main__':
    op=argparse.ArgumentParser();op.add_argument('--output',default='correct96');o=op.parse_args();go(f.Model(o))

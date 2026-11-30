"""Compare feasible scalar phases to the SDP bound on binding exhaustive rows."""
from types import SimpleNamespace
import numpy as np
from pathlib import Path
import json,argparse
from math import pi
from fixed24 import D,P,parent,action
from nested24 import precise
def matrix(tab,r):
    w,k=tab;n=len(r);i,j=np.triu_indices(n,1);h=np.zeros((n,n),complex)
    h[i,j]=k[j-i,r[i],r[j]]-1j*w[j-i,r[i],r[j]];h[j,i]=h[i,j].conj();h[np.diag_indices(n)]=k[0,r,r]
    return h
def scalar(h,rng,starts=18):
    n=len(h);u=np.exp(1j*rng.uniform(0,2*pi,(starts,n)))
    for k in range(4):u[k]=np.exp(1j*(2*k+1)*pi*np.arange(n)/n)
    ev,vec=np.linalg.eigh(h);u[4]=np.exp(1j*np.angle(vec[:,-1]))
    no=h.copy();np.fill_diagonal(no,0);field=u@no.T
    for it in range(150):
        for j in (range(n) if it%2==0 else reversed(range(n))):
            z=field[:,j];v=z/np.maximum(abs(z),1e-30);diff=v-u[:,j];u[:,j]=v;field+=diff[:,None]*no[:,j]
    return float(np.max(np.sum(u.conj()*(u@h.T),axis=1).real)/2)
def main(o):
    if o.family=='fine':
        import fine48 as f
        m=f.Model(SimpleNamespace(output='fine48fast',q=2,depth=2))
        b=m.physical(m.doc(np.load(m.folder/o.scan)['x']));rr=m.extract
        hard=np.load(m.folder/'exhaustive/difficult.npy');fac=1
    elif o.family=='48':
        import strong48 as f
        m=f.Strong(SimpleNamespace(output='correct48d3',depth=3));_,_,b=f.make(m,f.export(m,np.load(m.folder/o.scan)['x']));rr=m.outer.extract
        hard=np.load(m.folder/'exhaustive/difficult.npy');fac=2
    else:
        import level96 as f,replay96 as v
        m=f.Model(SimpleNamespace(output='correct96'));b,_,_=v.reconstruct(m,v.export(m,np.load(m.folder/o.scan)['x']));rr=lambda ix:m.extract(0,ix)
        hard=np.load(m.folder/'exact/difficult0.npy');fac=2
    rng=np.random.default_rng(5301);ix=np.unique(np.r_[np.arange(5),hard[:16],hard[-12:],rng.choice(hard,min(len(hard),14),replace=False)])
    tab=(b/P,np.zeros_like(b));out=[]
    for j,r in zip(ix,rr(ix.astype(int))):
        h=matrix(tab,r);d=precise(tab,r,.001)[0];cap=d.sum()/(2*fac);lo=scalar(h,rng)/fac
        out.append((cap,lo,int(j)))
    print('highest (SDP upper, scalar lower, profile)',sorted(out,reverse=True)[:10],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family');p.add_argument('scan');main(p.parse_args())

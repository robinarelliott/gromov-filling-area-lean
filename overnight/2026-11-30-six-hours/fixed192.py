"""Fixed-budget refinement of the 192-pair lift with independent exact shell feedback."""
import argparse,time
from math import pi
from pathlib import Path
import numpy as np,clarabel
from scipy import sparse
from fixed24 import D,P,action
from nested24 import precise
from level192 import Model,CHARGE
def fit(m):
    f=m.folder;dst=f/'fixed';dst.mkdir(exist_ok=True);state=dst/'state.npz';cap=float(m.floor+CHARGE)+4
    rng=np.random.default_rng(829331);n=len(m.c);base=float(action(m.parent))
    if state.exists():
        z=np.load(state);a,rhs,x,ctr,step,best=(z[k] for k in ('a','rhs','x','ctr','step','best'));step=int(step);best=float(best)
    else:
        x=m.initial() if hasattr(m,'initial') else np.zeros(n);ctr=x.copy();a=np.empty((0,n));rhs=np.empty(0);best=0.;step=0
    prev=[np.arange(12),np.arange(12)];hard=[{},{}]
    while time.time()<1796045240 and not (dst/'stop').exists():
        tabs=m.tables(x);hi=float(m.floor+CHARGE)
        for t in (0,1):
            ids=[m.starts[t][:-1],prev[t]]
            for h,sz in enumerate(np.diff(m.starts[t])):ids.append(m.starts[t][h]+rng.integers(sz,size=min(sz,7200 if step%6==0 else 1200)))
            pp=f/f'hard{t}.npy';hist=np.load(pp) if pp.exists() else np.array([],int)
            ids.append(hist[-170:]);ix=np.unique(np.concatenate(ids));rr=m.extract(t,ix);v=m.scan(t,tabs,rr,10,False)[0];kk=np.argsort(v)[-92:]
            ix=ix[kk];rr=rr[kk];v,im,re=m.scan(t,tabs,rr,75,True);sk=np.argsort(v)[-28:];ex=set(ix[sk[-7:]])
            ex.update(m.starts[t][:-1]);ex.update(hist[-6:]);ex.update(rng.integers(0,96 if t==0 else 60,4))
            ranked=sorted(((zz[0]@x+zz[1],j) for j,zz in hard[t].items()),reverse=True);ex.update(j for _,j in ranked[:10])
            if len(hist):ex.update(rng.choice(hist,min(7,len(hist)),replace=False))
            ex=np.array(sorted(ex),int);er=m.extract(t,ex);tf=tabs[1:] if t else (tabs[0],np.broadcast_to(0.,tabs[0].shape))
            zz=[precise(tf,r,.003) for r in er];hi=max(hi,float(v.max())+(float(CHARGE) if t else 0),max(z[0].sum()/(2 if t else 4) for z in zz)+(float(CHARGE) if t else 0))
            ff,raw=m.cuts(t,np.vstack([rr[sk],er]),np.vstack([im[sk],[z[1] for z in zz]]),np.vstack([re[sk],[z[2] for z in zz]]))
            assert np.max(abs((ff@x+raw)[:len(sk)]-v[sk]))<.5
            for j,feat,b in zip(ex,ff[len(sk):],raw[len(sk):]):hard[t][j]=(feat,b)
            a=np.vstack([a,ff]);rhs=np.r_[rhs,np.maximum(.01,cap-raw-.7-(float(CHARGE) if t else 0))];prev[t]=np.unique(np.r_[ex,ix[sk]])
        score=(base+m.c@x)*pi*pi/max(cap,hi)
        if step%5==0:
            if score>best:best=score;ctr=x.copy()
            tmp=f/'new-fixed.npz';np.savez_compressed(tmp,x=x,high=max(cap,hi),estimate=score);tmp.replace(f/f'scan-{70000+step:05}.npz')
            print('fixed 192',step,'sample',score,'at cap',(base+m.c@x)*pi*pi/cap,flush=True)
            tmp=dst/'next.npz';np.savez_compressed(tmp,a=a,rhs=rhs,x=x,ctr=ctr,step=step,best=best);tmp.replace(state)
        if len(rhs)>2300:
            keep=np.union1d(np.argsort(rhs-a@x)[:690],np.argsort(rhs-a@ctr)[:640]);a=a[keep];rhs=rhs[keep]
        rad=15+min(65,step/4);lo=np.minimum(0,ctr-rad);lo[m.n0:m.end]=0;upper=np.maximum(0,ctr+rad);rho=max(.000012,.00025/(1+step/50))
        mat=sparse.vstack([sparse.csr_matrix(a),sparse.eye(n),-sparse.eye(n)],format='csc');opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=65
        sol=clarabel.DefaultSolver(sparse.eye(n,format='csc')*rho,-m.c-rho*ctr,mat,np.r_[rhs,upper,-lo],[clarabel.NonnegativeConeT(mat.shape[0])],opt).solve()
        assert sol.x is not None and np.isfinite(sol.x).all() and 'Infeasible' not in str(sol.status)
        x=.48*x+.52*np.array(sol.x);step+=1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='level192');o=p.parse_args();fit(Model(o))

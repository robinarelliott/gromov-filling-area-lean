"""Refit directions at fixed norm using upper-bound failures from completed and active exact scans."""
from fixed24 import D,P,action,put
import level96 as f
import replay96
import numpy as np
from scipy import sparse
import clarabel,argparse,time
from math import pi
from nested24 import precise
def run(m):
    dest=m.folder;folder=dest/'fixed-search';folder.mkdir(exist_ok=True);state=folder/'state.npz'
    base=float(getattr(m,"base_action",action(m.parent)));n=len(m.c);cap=float(m.budget)+4.;rng=np.random.default_rng(620837)
    if state.exists():
        z=np.load(state);a,rhs,x,ctr,it,top=(z[k] for k in ('a','rhs','x','ctr','it','top'));it=int(it);top=float(top)
    else:
        scans=sorted(list(dest.glob('scan-6*.npz'))+(list(dest.glob(m.extra_seed_pattern)) if hasattr(m,'extra_seed_pattern') else []),key=lambda p:float(np.load(p)['estimate']),reverse=True)
        x=np.load(scans[0])['x']*.75 if scans else np.zeros(n);ctr=x.copy();a=np.empty((0,n));rhs=np.empty(0);top=0.;it=0
    previous=[set(),set()];cache=[{},{}]
    while time.time()<1796045240 and not (folder/'stop').exists():
        tabs=m.tables(x);hi=float(m.budget)
        for t in (0,1):
            bank=set(previous[t]);bank.update(m.starts[t][:-1]);bank.update(range(24 if t==0 else 12))
            for family in ('correct96','rebased96','signed96'):
                for rel in (f'exact/difficult{t}.npy',f'stress-latest{t}.npy',f'hard{t}.npy'):
                    p=D/family/rel
                    if p.exists():bank.update(np.load(p))
            bs=np.array(sorted(bank),int);add=[]
            for h,size in enumerate(np.diff(m.starts[t])):add.extend(m.starts[t][h]+rng.integers(size,size=min(size,9000 if it%5==0 else 2200)))
            ids=np.union1d(bs,add);ids=np.setdiff1d(ids,m.deferred) if t and hasattr(m,'deferred') else ids;rr=m.extract(t,ids);v=m.scan(t,tabs,rr,10,False)[0];ix=np.argsort(v)[-100:];v,im,re=m.scan(t,tabs,rr[ix],75,True)
            keep=np.argsort(v)[-28:];ex=set(ids[ix[keep[-8:]]]);ex.update(m.starts[t][:-1])
            # Select the historically worst SDP witnesses, including those missed by rank-three phase ascent.
            ranked=sorted(((z[0]@x+z[1],idx) for idx,z in cache[t].items()),reverse=True);ex.update(idx for _,idx in ranked[:14])
            for h in range(len(m.pools[t])):
                old=np.array([i for i in bank if m.starts[t][h]<=i<m.starts[t][h+1]],int)
                if len(old):ex.update(rng.choice(old,min(8,len(old)),replace=False))
            for family in ('correct96','rebased96'):
                pp=D/family/'exact'/f'difficult{t}.npy'
                if pp.exists():
                    q=np.load(pp);ex.update(rng.choice(q,min(12,len(q)),replace=False));ex.update(q[:3]);ex.update(q[-3:])
            ex=np.array(sorted(ex),int);ex=np.setdiff1d(ex,m.deferred) if t and hasattr(m,'deferred') else ex;er=m.extract(t,ex);tf=(tabs[0],np.zeros((1,1,1))) if not t else tabs[1:]
            if not t:tf=(tabs[0],np.broadcast_to(0.,tabs[0].shape))
            zz=[precise(tf,r,.002) for r in er];hi=max(hi,float(v.max()),max(z[0].sum()/(2 if t else 4) for z in zz))
            phi,raw=m.cuts(t,np.vstack([rr[ix[keep]],er]),np.vstack([im[keep],[z[1] for z in zz]]),np.vstack([re[keep],[z[2] for z in zz]]))
            assert np.max(abs((phi@x+raw)[:len(keep)]-v[keep]))<.5
            for idx,ff,orig in zip(ex,phi[len(keep):],raw[len(keep):]):cache[t][idx]=(ff,orig)
            a=np.vstack([a,phi]);rhs=np.r_[rhs,np.maximum(.018,cap-raw-.55)]
            previous[t]=set(ids[ix[keep]])
        if hasattr(m,'joint_cuts'):
            ff,raw,high=m.joint_cuts(tabs,it);hi=max(hi,high);a=np.vstack([a,ff]);rhs=np.r_[rhs,np.maximum(.018,cap-raw-.55)]
        score=(base+m.c@x)*pi*pi/max(cap,hi)
        if it%5==0:
            print('fixed 96',it,'robust sample',score,'action at cap',(base+m.c@x)*pi*pi/cap,flush=True)
            pp=dest/'next-fixed.npz';np.savez_compressed(pp,x=x,high=max(hi,cap),estimate=score);pp.replace(dest/f'scan-{80000+it:05}.npz')
            if score>top:ctr=x.copy();top=score
            pp=folder/'up.npz';np.savez_compressed(pp,x=x,a=a,rhs=rhs,ctr=ctr,it=it,top=top);pp.replace(state)
        if len(rhs)>2900:
            kk=np.union1d(np.argsort(rhs-a@x)[:860],np.argsort(rhs-a@ctr)[:800]);a=a[kk];rhs=rhs[kk]
        rad=20+min(58,it/3);lb=np.minimum(0,ctr-rad);ub=np.maximum(0,ctr+rad)
        cones=[clarabel.NonnegativeConeT(len(rhs)+2*n)]+[clarabel.PSDTriangleConeT(f.S) for _ in range(2*len(f.MODES))]
        mat=sparse.vstack([sparse.csr_matrix(a),sparse.eye(n),-sparse.eye(n),-sparse.eye(n,format='csr')[m.w48:m.end]],format='csc')
        rho=max(.00001,.00018/(1+it/65));opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=65
        sol=clarabel.DefaultSolver(sparse.eye(n,format='csc')*rho,-m.c-rho*ctr,mat,np.r_[rhs,ub,-lb,np.zeros(m.end-m.w48)],cones,opt).solve()
        assert sol.x is not None and np.isfinite(sol.x).all() and 'Infeasible' not in str(sol.status)
        x=.42*x+.58*np.asarray(sol.x);it+=1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='correct96');o=p.parse_args();run(f.Model(o))

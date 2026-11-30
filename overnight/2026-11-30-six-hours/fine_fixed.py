"""Fixed-budget cutting-plane search with exhaustive separation on the fine 48-grid."""
from fine48 import Model
from nested24 import precise
training_precise=precise
from doubling import integer_witness,matrix
from fixed24 import D,P,action,put
from fractions import Fraction
from math import pi
import argparse,ctypes,json,time
from pathlib import Path
import numpy as np
from scipy import sparse
import clarabel
def go(o,m):
    folder=m.folder/'fixedcap';folder.mkdir(exist_ok=True);state=folder/'master.npz';dest=folder/'verified.json'
    cap=m.floor+Fraction(o.padding);n=len(m.coeff);rng=np.random.default_rng(713466);baseact=float(action(m.base));zero=np.zeros_like(m.base)
    if state.exists():
        z=np.load(state);a,rhs,x,center,step,best=(z[h] for h in ('a','rhs','x','center','step','best'));step=int(step);best=float(best)
    else:x=np.zeros(n);center=x.copy();a=np.empty((0,n));rhs=np.empty(0);step=0;best=0.
    p=ctypes.c_void_p;fns=[]
    for lib in m.verify_files:
        fn=getattr(ctypes.CDLL(str(D/lib)),getattr(m,'verify_name','verify48'));fn.argtypes=[p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,p];fns.append(fn)
    hard={int(m.starts[h]+v) for h,size in enumerate(np.diff(m.starts)) for v in range(min(12,size))};active=np.arange(48)
    hp=folder/'binding.npy'
    if hp.exists():hard.update(np.load(hp))
    def check(r,b):
        left=np.arange(len(r))
        for fn,sw in ((fns[0],3),(fns[1],16),(fns[1],80)):
            if not len(left):break
            rr=np.ascontiguousarray(r[left],np.uint8);fl=np.empty(len(rr),np.uint8)
            fn(b.ctypes.data,rr.ctypes.data,len(rr),sw,int(2*P*cap),fl.ctypes.data);left=left[fl==0]
        return left
    while time.time()<1796045240 and not (folder/'stop').exists():
        doc=m.doc(x);b=m.physical(doc);tf=(b/P,zero)
        for pp in [m.folder/'exhaustive'/'difficult.npy',m.folder/'stress-latest.npy']:
            if pp.exists():hard.update(np.load(pp))
        if step%getattr(m,'separation_period',35)==0 and step>0:
            # Feed an exact failure from every part of every nontrivial shell.
            viol=[];remaining=[]
            for h,pool in enumerate(m.pool):
                for j in range(0,len(pool),24000):
                    rr=np.ascontiguousarray(pool[j:j+24000]);left=check(rr,b)
                    if len(left):
                        ids=m.starts[h]+j+left
                        if len(remaining)<75:remaining.extend(ids[:76-len(remaining)])
                        viol.extend(rng.choice(ids,min(len(ids),8),replace=False))
            if len(remaining)<=75:
                for j in remaining:
                    row=m.extract(np.array([j]))[0];dg=precise(tf,row,.001)[0]
                    if not integer_witness(matrix(b,row),dg,cap):break
                else:
                    ratio=action(b)/cap
                    if float(ratio)*pi*pi>float(Fraction(m.seed['ratio']))*pi*pi and (not dest.exists() or ratio>Fraction(json.loads(dest.read_text())['ratio'])):
                        doc.update(ratio=str(ratio),budget=str(cap/2),area=float(ratio)*pi*pi,source=f'fixed-{step}',profiles=np.diff(m.starts).tolist())
                        put(folder/f'proof-{step:05}.json',doc);put(dest,doc);print('Full fixed-cap exact certificate',doc['area'],flush=True)
            hard.update(viol);np.save(hp,np.array(sorted(hard),int));print('full exact separation',step,'witnesses sampled',len(viol),'action at cap',float(action(b)/cap)*pi*pi,flush=True)
        parts=[active,np.array(sorted(hard),int)]
        for h,size in enumerate(np.diff(m.starts)):parts.append(m.starts[h]+rng.integers(size,size=min(size,12500 if step%8==0 else 2600)))
        ids=np.unique(np.concatenate(parts));v=m.scan(b,ids,13,False)[0];ix=np.argsort(v)[-140:];hot=ids[ix];u,g=m.scan(b,hot,85,True);sel=np.argsort(u)[-48:]
        # Always use exact SDP cuts on representative root transitions, even when
        # the rank-three screening pass ranks those profiles below the frontier.
        ex=np.unique(np.r_[m.starts[:-1],hot[sel[-10:]],rng.choice(sorted(hard),min(28,len(hard)),replace=False),np.load(m.folder/'exhaustive'/'difficult.npy')[-12:] if (m.folder/'exhaustive'/'difficult.npy').exists() else np.empty(0,int)])
        rr=m.extract(ex);zz=[training_precise(tf,r,.002) for r in rr];high=max(float(u.max()),max(z[0].sum()/2 for z in zz))
        r=np.vstack([m.extract(hot[sel]),rr]);g=np.vstack([g[sel],[z[1] for z in zz]])
        sl=m.slot[m.j-m.i,r[:,m.i],r[:,m.j]];F=np.zeros((len(r),n+1));np.add.at(F,(np.arange(len(r))[:,None],sl),g)
        raw=(m.base[m.j-m.i,r[:,m.i],r[:,m.j]]*g).sum(1)/P
        assert np.max(abs((raw+F[:,1:]@x)[:len(sel)]-u[sel]))<.16
        assert raw.max()<float(cap)+.08,('invalid zero center',raw.max(),cap)
        a=np.vstack([a,F[:,1:]]);rhs=np.r_[rhs,np.maximum(.016,float(cap)-raw-.25)]
        score=(baseact+m.coeff@x)*pi*pi/max(float(cap),high);active=np.unique(np.r_[hot,ex])
        if step%8==0:
            print('fixed trial',step,'sample',score,'action at fixed budget',(baseact+m.coeff@x)*pi*pi/float(cap),flush=True)
            tmp=m.folder/'fixed-trial.npz';np.savez_compressed(tmp,x=x,high=high,estimate=score);tmp.replace(m.folder/f'scan-{90000+step:05}.npz')
            if score>best:best=score;center=x.copy()
        if step%5==0:
            pp=folder/'stage.npz';np.savez_compressed(pp,x=x,center=center,a=a,rhs=rhs,step=step,best=best);pp.replace(state)
        if len(rhs)>4200:
            kk=np.union1d(np.argsort(rhs-a@x)[:1350],np.argsort(rhs-a@center)[:1200]);a=a[kk];rhs=rhs[kk]
        # Zero is always feasible, so permit motion back to it on every coordinate.
        rad=45+min(160,step*.35);upper=np.maximum(0,center+rad);lower=np.minimum(0,center-rad);rho=max(.000006,.00015/(1+step/80))
        mat=sparse.vstack([sparse.csr_matrix(a),sparse.eye(n),-sparse.eye(n)],format='csc')
        opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=85
        sol=clarabel.DefaultSolver(sparse.eye(n,format='csc')*rho,-m.coeff-rho*center,mat,np.r_[rhs,upper,-lower],[clarabel.NonnegativeConeT(mat.shape[0])],opt).solve()
        assert sol.x is not None and np.isfinite(sol.x).all() and 'Infeasible' not in str(sol.status)
        x=.5*x+.5*np.array(sol.x);step+=1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='fine48fast');p.add_argument('--q',type=int,default=2);p.add_argument('--depth',type=int,default=2)
    p.add_argument('--padding',type=int,default=2);p.add_argument('--parentfine',type=Path);o=p.parse_args();go(o,Model(o))

"""Refit the endpoint coefficients on a nonuniform grid, with a globally certified contracted starting table."""
import argparse,ctypes,json,time
from pathlib import Path
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
from math import pi
import numpy as np
import clarabel
from scipy import sparse
from fixed24 import D,P,put
from adaptive_bins import make,quad
from fringe_count import orb
from nested24 import precise
from doubling import matrix,integer_witness
from structure_check import physical
from fringe_fit import Model as Scanner
class Model:
    def __init__(self,o):
        self.o=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True);meta=self.folder/'parent.json'
        if not meta.exists():
            par='band48/planar/proof-scan-90440.json' if o.n==48 else 'exacthull96/exact/proof-scan-00001.json'
            put(meta,dict(family=par.split('/')[0],file=par,proof=json.loads((D/par).read_text())))
        pm=json.loads(meta.read_text());self.seed=pm['proof'];parent,self.floor=make(pm['family'],self.seed);n,b,_=parent.shape
        self.n=n;self.b=b;self.q=b//n;stem='shift'+str(n)+'q'+str(self.q)+'d'+str(o.depth);self.stem=stem
        src=D/'words'/stem;self.grid=np.loadtxt(src.with_suffix('.grid'),dtype=np.int64);U=self.grid[-1]//b
        assert np.all(self.grid+self.grid[::-1]==b*U) and np.all(np.diff(self.grid)>0)
        cl=np.clip(np.arange(b),o.depth,b-1-o.depth);self.base=np.ascontiguousarray(parent[:,cl[:,None],cl]);self.parent=parent
        # Every possible adjacent jump on the new grid maps to an ordinary permitted step.
        for a in range(b):
            for k in range(a+1,b):
                if self.grid[k]-self.grid[a+1]>=self.q*U:break
                assert abs(cl[k]-cl[a])<=self.q
        self.baseact=quad(self.base,self.grid,False)[0];self.i,self.j=np.triu_indices(n,1);self.slot=np.zeros(parent.shape,np.int32);ids={};co=[0];w=np.diff(self.grid);s=self.grid;B=s[-1]
        def corner(h):
            return np.maximum(0,h-s[:-1,None]-s[None,:-1])**2-np.maximum(0,h-s[1:,None]-s[None,:-1])**2-np.maximum(0,h-s[:-1,None]-s[None,1:])**2+np.maximum(0,h-s[1:,None]-s[None,1:])**2
        for d in range(1,n):
            a1=corner(d*self.q*U);a2=corner(B-d*self.q*U);mass=2*w[:,None]*w-a1-a1[::-1,::-1]-a2[:,::-1]-a2[::-1,:]
            for a,t in zip(*np.nonzero(mass)):
                if min(a,t,b-1-a,b-1-t)>o.depth:continue
                key=orb(n,b,d,a,t)
                if key not in ids:ids[key]=len(co);co.append(0)
                j=ids[key];self.slot[d,a,t]=j;co[j]+=(n-d)*int(mass[a,t])
        self.c=np.array(co[1:])/(2.*B*B);self.pool=[]
        for h in range(o.depth+1):self.pool.append(np.memmap(D/'words'/f'n{n}-q{self.q}-r{h}.bin',np.uint8,'r').reshape(-1,n))
        self.pool.append(np.memmap(src.with_suffix('.bin'),np.uint8,'r').reshape(-1,n));self.starts=np.cumsum([0]+list(map(len,self.pool)))
        self.kernel=getattr(ctypes.CDLL(str(D/('phase96.dylib' if n==96 else 'phase48q2.dylib'))),'scan'+str(n));p=ctypes.c_void_p;self.kernel.argtypes=[p,p,ctypes.c_int,ctypes.c_int,p,p,ctypes.c_int]
        self.fns=[]
        for lib in (['sparsegram96','gram96_4096_160','verify96'] if n==96 else ['fastgram48q2','fastgram48q2','verify48q2']):
            f=getattr(ctypes.CDLL(str(D/(lib+'.dylib'))),'verify'+str(n));f.argtypes=[p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,p];self.fns.append(f)
    def extract(self,ids):
        h=np.searchsorted(self.starts[1:],ids,side='right');out=np.empty((len(ids),self.n),np.uint8)
        for k in np.unique(h):selected=h==k;out[selected]=self.pool[k][ids[selected]-self.starts[k]]
        return out
    scan=Scanner.scan
    def table(self,dx):
        dx=np.asarray(dx,np.int64);assert len(dx)==len(self.c) and abs(dx).max()<2**24
        b=self.base+np.r_[0,dx][self.slot];assert abs(b).max()<2**25;physical(b);return b
    def check(self,t,r,cap):
        idx=np.arange(len(r))
        for f,sw in zip(self.fns,(3,14,72)):
            if not len(idx):break
            a=np.ascontiguousarray(r[idx]);flag=np.empty(len(a),np.uint8);f(t.ctypes.data,a.ctypes.data,len(a),sw,int(2*P*cap),flag.ctypes.data);idx=idx[flag==0]
        return idx
def fit(m):
    f=m.folder;state=f/'fit.npz';rng=np.random.default_rng(57120);cap=float(m.floor)+2.;n=len(m.c);base=float(m.baseact)
    if state.exists():
        z=np.load(state);x,ctr,A,rhs,it,best=(z[k] for k in ('x','ctr','A','rhs','it','best'));it=int(it);best=float(best)
    else:
        # Transfer coefficients exposed on the old grid to a first trial, damping the largest changes.
        wanted=np.zeros(n+1);wanted[m.slot.ravel()]=(m.parent-m.base).ravel()/P
        x=.4*wanted[1:];ctr=x.copy();A=np.empty((0,n));rhs=np.empty(0);it=0;best=0.
    hard={};active=m.starts[:-1];diff=m.j-m.i
    print('contracted global fallback',float(m.baseact/m.floor)*pi*pi,'variables',n,'word counts',np.diff(m.starts),flush=True)
    while time.time()<1796045240:
        t=m.table(np.rint(P*x));z=np.broadcast_to(0.,t.shape);tf=(t/P,z);ids=[active,m.starts[:-1]];ex=set(m.starts[:-1])
        for h,sz in enumerate(np.diff(m.starts)):ids.append(m.starts[h]+rng.integers(sz,size=min(sz,11000 if it%6==0 else 2200)))
        hp=f/'difficult.npy'
        if hp.exists():hot=np.load(hp);ids.append(hot);ex.update(hot[:15]);ex.update(rng.choice(hot,min(len(hot),10),False))
        ids=np.unique(np.concatenate(ids));v=m.scan(t,ids,12,False)[0];hot=ids[np.argsort(v)[-95:]];v,g=m.scan(t,hot,85,True);sl=np.argsort(v)[-28:]
        ex.update(hot[sl[-9:]]);ranks=sorted(((a@x+b,i) for i,(a,b) in hard.items()),reverse=True);ex.update(i for _,i in ranks[:12]);ex=np.array(sorted(ex),int)
        er=m.extract(ex);zz=[precise(tf,r,.002) for r in er];hi=max(cap,float(v.max()),max(d[0].sum()/2 for d in zz))
        r=np.vstack([m.extract(hot[sl]),er]);g=np.vstack([g[sl],[d[1] for d in zz]]);ss=m.slot[diff,r[:,m.i],r[:,m.j]];ff=np.zeros((len(r),n+1));np.add.at(ff,(np.arange(len(r))[:,None],ss),g);F=ff[:,1:];orig=(m.base[diff,r[:,m.i],r[:,m.j]]*g).sum(1)/P
        assert max(abs((F@x+orig)[:len(sl)]-v[sl]))<.25
        for i,row,b in zip(ex,F[len(sl):],orig[len(sl):]):hard[i]=(row,b)
        A=np.vstack([A,F]);rhs=np.r_[rhs,np.maximum(.01,cap-orig-.3)];active=hot[sl];score=(base+m.c@x)*pi*pi/hi
        if it%5==0:
            pp=f/'write.npz';np.savez_compressed(pp,x=x,estimate=score,high=hi);pp.replace(f/f'scan-{it:05}.npz')
            print('shifted grid',it,'sample',score,'at cap',(base+m.c@x)*pi*pi/cap,flush=True)
            if score>best:best=score;ctr=x.copy()
            pp=f/'state-tmp.npz';np.savez_compressed(pp,x=x,ctr=ctr,A=A,rhs=rhs,it=it,best=best);pp.replace(state)
        if len(A)>3500:
            ix=np.union1d(np.argsort(A@x-rhs)[-1300:],np.argsort(A@ctr-rhs)[-800:]);A=A[ix];rhs=rhs[ix]
        rad=95+min(250,it*1.3);rho=max(.000002,.000055/(1+it/55));mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(A),-np.ones((len(A),1))]),sparse.eye(n+1),-sparse.eye(n+1)],format='csc')
        so=clarabel.DefaultSettings();so.verbose=False;so.max_threads=1;so.max_iter=75
        res=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(n,rho),1e-9],format='csc'),np.r_[-m.c-rho*ctr,.625],mat,np.r_[rhs,np.maximum(0,ctr+rad),6000.,-np.minimum(0,ctr-rad),0.],[clarabel.NonnegativeConeT(mat.shape[0])],so).solve()
        assert res.x is not None and 'Infeasible' not in str(res.status);x=.4*x+.6*np.array(res.x[:-1]);it+=1
def exhaust(m,doc,cap,prior,strict):
    w=m.table(doc['delta']);ac=quad(w,m.grid,False)[0];assert cap>=m.floor
    tf=(w/P,np.broadcast_to(0.,w.shape));f=m.folder;bad={};hp=f/'difficult.npy'
    if hp.exists():bad.update({int(i):0 for i in np.load(hp)})
    with ThreadPoolExecutor(m.o.workers) as ex:
        for h,pool in enumerate(m.pool):
            for off in range(0,len(pool),m.o.workers*15000):
                js=[(s,ex.submit(m.check,w,pool[s:s+15000],cap)) for s in range(off,min(len(pool),off+m.o.workers*15000),15000)]
                for s,job in js:
                    left=job.result()
                    for j in left:
                        row=pool[s+j];d=precise(tf,row,.001)[0];mat=matrix(w,row)
                        if integer_witness(mat,d,cap):continue
                        if strict:raise AssertionError((h,s+j))
                        bad[int(m.starts[h]+s+j)]=float(d.sum()/2);np.save(hp,np.array(sorted(bad,key=bad.get,reverse=True),int))
                        cap=max(cap,Fraction(int(np.ceil(16*(d.sum()/2+.2))),16))
                        while not integer_witness(mat,d,cap):cap+=1
                        if ac/cap<=prior:return
            print('Complete nonuniform shell',h,len(pool),float(ac/cap)*pi*pi,flush=True)
    return ac/cap,cap
def audit(m,o):
    if o.verify:
        doc=json.loads(o.verify.read_text());assert doc['grid_points']==m.grid.tolist() and doc['parent_ratio']==m.seed['ratio'];r,_=exhaust(m,doc,Fraction(doc['physical_budget']),None,True);assert str(r)==doc['ratio'];print('Strict fitted nonuniform replay',r,float(r)*pi*pi,flush=True);return
    done=set();dest=m.folder/'verified.json'
    while time.time()<1796045240:
        ps=[p for p in m.folder.glob('scan-*.npz') if p not in done]
        if not ps:time.sleep(12);continue
        p=max(ps,key=lambda p:float(np.load(p)['estimate']));z=np.load(p);prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else Fraction(m.seed['ratio'])
        if float(z['estimate'])<max(o.threshold,float(prior)*pi*pi+.0002):time.sleep(12);continue
        doc=dict(delta=np.rint(P*z['x']).astype(int).tolist(),grid_points=m.grid.tolist(),grid=m.stem,n=m.n,q=m.q,depth=o.depth,parent_ratio=m.seed['ratio'])
        cap=max(m.floor,Fraction(int(np.ceil(8*(float(z['high'])+.2))),8));done.add(p);print('Testing nonuniform',p.name,float(z['estimate']),flush=True)
        res=exhaust(m,doc,cap,prior,False)
        if res:
            r,cap=res;doc.update(source=p.name,ratio=str(r),area=float(r)*pi*pi,physical_budget=str(cap),profiles=np.diff(m.starts).tolist());put(m.folder/('proof-'+p.stem+'.json'),doc);put(dest,doc);print('Verified nonuniform calibration',doc['area'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--n',type=int,required=True);p.add_argument('--depth',type=int,required=True);p.add_argument('--audit',action='store_true');p.add_argument('--workers',type=int,default=3);p.add_argument('--threshold',type=float,default=6.125);p.add_argument('--verify',type=Path);o=p.parse_args();m=Model(o);audit(m,o) if o.audit or o.verify else fit(m)

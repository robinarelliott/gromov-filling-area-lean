"""Jointly fit a 96-bin correction and a 192-bin correction to the same certified 96-pair form."""
import argparse,ctypes,json,time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import pi
from pathlib import Path
from types import SimpleNamespace
import clarabel
import numpy as np
from scipy import sparse
from fringe_fit import Model
from fixed24 import D,P,action,put
from nested24 import precise
from doubling import matrix,integer_witness
from structure_check import physical
END=1796045240
class Joint:
    def __init__(self):
        self.folder=D/'multifringe96';self.folder.mkdir(exist_ok=True)
        self.ms=[Model(SimpleNamespace(n=96,q=q,limit=lim,output=f)) for q,lim,f in [(1,900000,'fringe96wide'),(2,350000,'fringe96fine')]]
        c,f=self.ms
        assert np.array_equal(c.base.repeat(2,1).repeat(2,2),f.base) and c.floor==f.floor
        self.floor=c.floor;self.baseaction=action(c.base)
    def tables(self,doc):
        c,f=self.ms
        assert doc['parent_ratio']==c.seed['ratio'] and doc['spec_sha']==[m.spec_sha for m in self.ms]
        dx=[np.array(t,np.int64) for t in doc['delta']]
        assert all(len(t)==len(m.coeff) and abs(t).max()<2**24 for t,m in zip(dx,self.ms))
        coarse=c.base+np.r_[0,dx[0]][c.slot];fine=coarse.repeat(2,1).repeat(2,2)+np.r_[0,dx[1]][f.slot]
        for t in (coarse,fine):assert abs(t).max()<2**25;physical(t)
        return coarse,fine
    def doc(self,dx):
        return dict(n=96,delta=[np.rint(z*P).astype(int).tolist() for z in dx],spec_sha=[m.spec_sha for m in self.ms],parent_ratio=self.ms[0].seed['ratio'])
def basis(m,rng):
    ps=sorted(m.folder.glob('scan-*.npz'));arr=[np.load(p)['x'] for p in ps]
    arr=np.array([v for v in arr if np.linalg.norm(v)>.01]);u,s,v=np.linalg.svd(arr,full_matrices=False)
    # Supplement learned directions with localized changes, keeping the fitting problem small.
    groups={}
    for i,(d,a,b) in enumerate(m.pairs):
        k=(min(a,b,m.base.shape[1]-1-a,m.base.shape[1]-1-b)//(2 if m.opt.q==2 else 1),min(d,96-d)//8)
        groups.setdefault(k,[]).append(i)
    add=[]
    for ids in groups.values():
        z=np.zeros(len(m.coeff));z[ids]=1.;add.append(z)
    vec=np.vstack([v[:min(12,len(v))]*np.sqrt(len(m.coeff)),*add])
    return vec
def train(j):
    ms=j.ms;folder=j.folder;state=folder/'fit.npz';fbase=float(j.baseaction);cap=float(j.floor)+2
    rng=np.random.default_rng(7956101);bp=folder/'basis.npz'
    if bp.exists():bfile=np.load(bp);bs=[bfile[k] for k in ('c','f')]
    else:bs=[basis(m,rng) for m in ms];np.savez_compressed(bp,c=bs[0],f=bs[1])
    ds=[len(t) for t in bs];n=sum(ds);c=np.concatenate([b@m.coeff for b,m in zip(bs,ms)])
    if state.exists():
        z=np.load(state);x,ctr,A,rhs,step,best=(z[k] for k in ('x','ctr','A','rhs','step','best'));step=int(step);best=float(best)
    else:x=np.zeros(n);ctr=x.copy();A=np.empty((0,n));rhs=np.empty(0);step=0;best=0.
    hard=[{},{}];active=[np.arange(48),np.arange(48)]
    while time.time()<END:
        dx=[v@b for b,v in zip(bs,np.split(x,[ds[0]]))];doc=j.doc(dx);tabs=j.tables(doc);high=cap
        for h,(m,tab) in enumerate(zip(ms,tabs)):
            pp=[active[h],m.starts[:-1]];extra=set(m.starts[:-1])
            for path in (m.folder/'exhaustive'/'difficult.npy',m.folder/'fixedcap'/'binding.npy',folder/f'hard-{h}.npy'):
                if path.exists():
                    hot=np.load(path);pp.append(hot);extra.update(rng.choice(hot,min(len(hot),12),replace=False))
            for start,size in zip(m.starts,np.diff(m.starts)):pp.append(start+rng.integers(size,size=min(size,5500 if step%6==0 else 1200)))
            ids=np.unique(np.concatenate(pp));v=m.scan(tab,ids,12,False)[0];ids=ids[np.argsort(v)[-76:]]
            v,g=m.scan(tab,ids,82,True);sel=np.argsort(v)[-24:]
            extra.update(ids[sel[-7:]]);score=sorted(((a@x-r,i) for i,(a,r) in hard[h].items()),reverse=True);extra.update(i for _,i in score[:10])
            ex=np.array(sorted(extra),int);rr=m.extract(ex);tf=(tab/P,np.broadcast_to(0.,tab.shape));zz=[precise(tf,r,.002) for r in rr]
            high=max(high,float(v.max()),max(z[0].sum()/2 for z in zz))
            rr=np.vstack([m.extract(ids[sel]),rr]);gg=np.vstack([g[sel],[z[1] for z in zz]])
            gap=m.j-m.i;aa=rr[:,m.i];bb=rr[:,m.j];base=(m.base[gap,aa,bb]*gg).sum(1)/P
            blocks=[]
            for k,(mm,bs0) in enumerate(zip(ms,bs)):
                if k>h:blocks.append(np.zeros((len(rr),len(bs0))));continue
                div=2 if h>k else 1;sl=mm.slot[gap,aa//div,bb//div];ff=np.zeros((len(rr),len(mm.coeff)+1));np.add.at(ff,(np.arange(len(rr))[:,None],sl),gg);blocks.append(ff[:,1:]@bs0.T)
            feat=np.hstack(blocks);assert max(abs((base+feat@x)[:len(sel)]-v[sel]))<.2
            rhs1=cap-base-.2
            for index,a,r in zip(ex,feat[len(sel):],rhs1[len(sel):]):hard[h][index]=(a,r)
            A=np.vstack([A,feat]);rhs=np.r_[rhs,rhs1];active[h]=ids[sel]
        est=(fbase+c@x)*pi*pi/high
        if step%4==0:
            print('joint two-grid',step,'sample',est,'at cap',(fbase+c@x)*pi*pi/cap,flush=True)
            pp=folder/'trial.npz';np.savez_compressed(pp,coarse=dx[0],fine=dx[1],estimate=est,high=high);pp.replace(folder/f'scan-{step:05}.npz')
            if est>best:best=est;ctr=x.copy()
        if step%5==0:
            pp=folder/'next.npz';np.savez_compressed(pp,x=x,ctr=ctr,A=A,rhs=rhs,step=step,best=best);pp.replace(state)
        if len(A)>4000:
            ix=np.union1d(np.argsort(A@x-rhs)[-1400:],np.argsort(A@ctr-rhs)[-1100:]);A=A[ix];rhs=rhs[ix]
        rho=.000012;rad=80+min(step,90)
        mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(A),-np.ones((len(A),1))]),sparse.eye(n+1),-sparse.eye(n+1)],format='csc')
        so=clarabel.DefaultSettings();so.max_threads=1;so.verbose=False;so.max_iter=80
        sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(n,rho),1e-9],format='csc'),np.r_[-c-rho*ctr,.622],mat,
          np.r_[rhs,np.maximum(0,ctr+rad),5000.,-np.minimum(0,ctr-rad),0.],[clarabel.NonnegativeConeT(mat.shape[0])],so).solve()
        assert sol.x is not None and np.isfinite(sol.x).all() and 'Infeasible' not in str(sol.status)
        x=.45*x+.55*np.array(sol.x[:-1]);step+=1
def check(j,doc,cap,prior,workers,strict):
    tabs=j.tables(doc);act=action(tabs[1]);assert cap>=j.floor
    for k,(m,tab) in enumerate(zip(j.ms,tabs)):
        fns=[];ptr=ctypes.c_void_p
        for lib in m.verify_files:
            fn=getattr(ctypes.CDLL(str(D/lib)),m.verify_name);fn.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int64,ptr];fns.append(fn)
        def chunk(start,cc):
            rr=m.words[start:start+24000];ls=np.arange(len(rr))
            for fn,sw in ((fns[0],3),(fns[0],10),(fns[1],68)):
                if not len(ls):break
                r=np.ascontiguousarray(rr[ls]);flags=np.empty(len(r),np.uint8)
                fn(tab.ctypes.data,r.ctypes.data,len(r),sw,int(2*P*cc),flags.ctypes.data);ls=ls[flags==0]
            return start+ls
        hp=j.folder/f'hard-{k}.npy';bank=set(np.load(hp)) if hp.exists() else set();tf=(tab/P,np.broadcast_to(0.,tab.shape))
        with ThreadPoolExecutor(workers) as ex:
            for off in range(0,len(m.words),workers*24000):
                jobs=[ex.submit(chunk,st,cap) for st in range(off,min(off+workers*24000,len(m.words)),24000)]
                for job in jobs:
                    ids=job.result();bank.update(ids[:30])
                    if len(ids) and not strict:np.save(hp,np.array(sorted(bank),int))
                    for i in ids:
                        row=m.words[i];d=precise(tf,row,.001)[0];mat=matrix(tab,row)
                        if integer_witness(mat,d,cap):continue
                        if strict:raise ArithmeticError((k,i))
                        cap=max(cap,Fraction(int(np.ceil(16*(d.sum()/2+.25))),16))
                        while not integer_witness(mat,d,cap):cap+=1
                        if act/cap<=prior:return
                if off%(workers*24000*8)==0:print('coverage',k,off,len(m.words),'area',float(act/cap)*pi*pi,flush=True)
                if not strict and time.time()>=END:return
    return act/cap,cap
def audit(j,o):
    peers=j.folder/'exact';peers.mkdir(exist_ok=True);dest=peers/'verified.json'
    if o.verify:
        doc=json.loads(o.verify.read_text());r,cap=check(j,doc,2*Fraction(doc['budget']),None,o.workers,True)
        assert str(r)==doc['ratio'];print('Independent joint replay',r,float(r)*pi*pi,flush=True);return
    tried=set()
    while time.time()<END:
        paths=[p for p in j.folder.glob('scan-*.npz') if p.name not in tried]
        prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else Fraction(j.ms[0].seed['ratio'])
        if not paths:time.sleep(15);continue
        best=max(paths,key=lambda p:float(np.load(p)['estimate']));z=np.load(best)
        if float(z['estimate'])<max(o.threshold,float(prior)*pi*pi+.0003):time.sleep(15);continue
        print('Auditing',best.name,float(z['estimate']),flush=True)
        doc=j.doc([z['coarse'],z['fine']]);cap=max(j.floor,Fraction(int(np.ceil((float(z['high'])+.4)*8)),8));res=check(j,doc,cap,prior,o.workers,False);tried.add(best.name)
        if res:
            r,cap=res;doc.update(ratio=str(r),budget=str(cap/2),area=float(r)*pi*pi,source=best.name,profiles=[len(m.words) for m in j.ms])
            put(peers/('proof-'+best.stem+'.json'),doc);put(dest,doc);print('Exact joint two-grid bound',doc['area'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');p.add_argument('--verify',type=Path);p.add_argument('--workers',type=int,default=3);p.add_argument('--threshold',type=float,default=6.1265);o=p.parse_args()
    j=Joint()
    if o.verify or o.audit:audit(j,o)
    else:train(j)

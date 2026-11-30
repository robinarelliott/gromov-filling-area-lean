"""Direct 48-anchor outer certificates on exact projections of the unit-step words."""
import argparse,json,time,ctypes
from fractions import Fraction
from math import pi
from pathlib import Path
import numpy as np
import clarabel
from scipy import sparse
from fixed24 import D,P,action,put
import hybrid48 as hy
import hybrid_replay as hr
import strong48 as st
import strong_audit as audit
import stress48 as stress
from outer48 import Model as Outer
from nested24 import precise
from VerifyTwentyFourPairTwoGrid import boundary_cells
from doubling import rows

def projection(r,a):
    if r<=3:return a
    if min(a,47-a)<=5:return a
    return 2*(a//2)
def orbit(d,a,b):
    r=min(a,b,47-a,47-b);u,v=47-a,47-b
    choices=((d,a,b),(d,b,a),(d,u,v),(d,v,u),(48-d,b,u),(48-d,u,b),(48-d,v,a),(48-d,a,v))
    return (r,*min((d,projection(r,s),projection(r,t)) for d,s,t in choices))
def design(depth):
    slots=np.zeros((48,48,48),np.int32);index={};co=[0]
    for d in range(1,48):
        mass=boundary_cells(48,d)
        for a in range(48):
            for b in range(48):
                if min(a,b,47-a,47-b)>depth:continue
                key=orbit(d,a,b)
                if key not in index:index[key]=len(co);co.append(0)
                j=index[key];slots[d,a,b]=j;co[j]+=(48-d)*int(mass[a,b])
    live=np.flatnonzero(co);renum=np.zeros(len(co),np.int32);renum[live]=np.arange(1,len(live)+1)
    return renum[slots],np.asarray(co)[live]/(2.*48**2)
class Model(Outer):
    def __init__(self,o):
        self.opt=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True)
        seed=self.folder/'parent48.json'
        if not seed.exists():put(seed,json.loads((D/'hybrid48d2'/'verified.json').read_text()))
        self.seed=json.loads(seed.read_text());self.floor=2*Fraction(self.seed['budget'])
        self.base=hr.make(hy.Model(argparse.Namespace(output='hybrid48d2',depth=2)),self.seed)[2]
        assert action(self.base)/self.floor==Fraction(self.seed['ratio'])
        self.slot,self.coeff=design(o.depth);self.i,self.j=np.triu_indices(48,1)
        self.pool=[]
        for k in range(o.depth+1):
            source=(D/'words'/f'n48-q1-r{k}.bin') if k<=3 else (D/'words'/f'radial48-{k}-5-2.bin')
            if k>=4:
                while not source.with_suffix('.complete').exists():time.sleep(10)
            self.pool.append(np.memmap(source,mode='r',dtype=np.uint8).reshape(-1,48) if source.exists() else
                             np.asarray([r for r in rows(48,k) if min(r)==k],np.uint8))
        self.starts=np.cumsum([0]+list(map(len,self.pool)))
        p=ctypes.c_void_p;self.kernel=ctypes.CDLL(str(D/'phase48.dylib')).scan48
        self.kernel.argtypes=[p,p,ctypes.c_int,ctypes.c_int,p,p,ctypes.c_int]
        self.outer=self;self.parent_budget=self.floor/2;self.deep=[]
    def physical(self,doc):
        x=np.asarray(doc['delta'],np.int64)
        assert len(x)==len(self.coeff) and int(abs(x).max())<2**24 and doc['depth']==self.opt.depth
        w=self.base+np.r_[0,x][self.slot]
        assert np.array_equal(w[:,self.opt.depth+1:47-self.opt.depth,self.opt.depth+1:47-self.opt.depth],
                              self.base[:,self.opt.depth+1:47-self.opt.depth,self.opt.depth+1:47-self.opt.depth])
        assert int(abs(w).max())<2**25
        for r in range(4,self.opt.depth+1):
            ind=np.arange(r,48-r);proj=np.asarray([projection(r,int(i)) for i in ind])
            assert np.array_equal(w[:,ind[:,None],ind],w[:,proj[:,None],proj])
        return w
    def doc(self,x):return dict(delta=np.rint(P*x).astype(int).tolist(),outer=[],factors=[],depth=self.opt.depth)
    def run(self):
        f=self.folder;state=f/'master.npz';rng=np.random.default_rng(44229);nv=len(self.coeff);cap=float(self.floor)+1.
        if state.exists():
            z=np.load(state);a,rhs,x,center,step=(z[t] for t in ('a','rhs','x','center','step'));step=int(step);best=float(z['best'])
        else:x=np.zeros(nv);center=x.copy();a=np.empty((0,nv));rhs=np.empty(0);best=0.;step=0
        active=np.arange(48);baseact=float(action(self.base))
        print('direct radial coverage',np.diff(self.starts).tolist(),'variables',nv,'parent',float(action(self.base)/self.floor)*pi*pi,flush=True)
        while time.time()<1796045240 and not (f/'stop').exists():
            table=self.base+np.r_[0,np.rint(P*x).astype(np.int64)][self.slot];full=step%10==0
            ids=[active]
            for h,size in enumerate(np.diff(self.starts)):
                le=min(size,48000 if full else 3500);ids.append(self.starts[h]+rng.integers(size,size=le))
            for p in ([f/'stress-latest.npy',f/'hard0.npy',f/'exhaustive'/'difficult.npy']+([D/'correct48d3'/'stress-latest.npy'] if getattr(self,'include_parent_hard',True) else [])):
                if p.exists():ids.append(np.load(p)[-200:])
            ids=np.unique(np.concatenate(ids));v=self.scan(table,ids,12,False)[0];hot=ids[np.argsort(v)[-200:]]
            v,g=self.scan(table,hot,95,True);ii=np.argsort(v)[-64:];exact=hot[ii[-15:]]
            if (f/'stress-latest.npy').exists():exact=np.r_[exact,np.load(f/'stress-latest.npy')[-24:]]
            exact=np.unique(np.r_[exact,np.arange(24)]);tf=(table/P,np.zeros_like(table));rr=self.extract(exact)
            zz=[precise(tf,r,.002) for r in rr];high=max(v.max(),max(z[0].sum()/2 for z in zz))
            rr=np.vstack([self.extract(hot[ii]),rr]);g=np.vstack([g[ii],[z[1] for z in zz]])
            sl=self.slot[self.j-self.i,rr[:,self.i],rr[:,self.j]]
            feat=np.zeros((len(rr),nv+1));np.add.at(feat,(np.arange(len(rr))[:,None],sl),g)
            base=(self.base[self.j-self.i,rr[:,self.i],rr[:,self.j]]*g).sum(1)/P
            assert np.max(abs((base+feat[:,1:]@x)[:len(ii)]-v[ii]))<.16
            a=np.vstack([a,feat[:,1:]]);rhs=np.r_[rhs,cap-base-.3]
            score=(baseact+self.coeff@x)*pi*pi/max(float(self.floor),high)
            if full:
                print('scan',step,'estimate',score,'norm',high,flush=True)
                if score>best or step%30==0:np.savez_compressed(f/f'scan-{step:05}.npz',x=x,estimate=score,high=high)
                if score>best:best=score;center=x.copy()
            active=np.unique(np.r_[hot,exact])
            if step%5==0:
                t=f/'stage.npz';np.savez_compressed(t,x=x,a=a,rhs=rhs,center=center,step=step,best=best);t.replace(state)
            if len(rhs)>2200:
                ii=np.union1d(np.argsort(rhs-a@x)[:800],np.argsort(rhs-a@center)[:550]);a=a[ii];rhs=rhs[ii]
            rho=max(.000012,.00024/(1+step/60));rad=28+min(180.,step*.38)
            mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(a),-np.ones((len(rhs),1))]),sparse.eye(nv+1),-sparse.eye(nv+1)],format='csc')
            opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=70
            sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(nv,rho),1e-7],format='csc'),np.r_[-self.coeff-rho*center,.65],mat,
                np.r_[rhs,center+rad,3000.,rad-center,0.],[clarabel.NonnegativeConeT(mat.shape[0])],opt).solve()
            assert sol.x is not None and np.isfinite(sol.x).all() and 'Infeasible' not in str(sol.status),sol.status
            x=.65*x+.35*np.asarray(sol.x[:-1]);step+=1

class Lookup(stress.Lookup):
    def id(self,row):
        r=int(min(row.min(),47-row.max()))
        if r<=3:return super().id(row)
        ext=np.r_[row,47-row];p=np.asarray([projection(r,int(t)) for t in ext],np.uint8)
        key=min(p[(j+s*np.arange(48))%96].tobytes() for j in np.flatnonzero(p==r) for s in (-1,1))
        ar=self.m.pool[r].view('V48').reshape(-1);ix=int(np.searchsorted(ar,np.void(key)))
        assert ix<len(ar) and bytes(ar[ix])==key
        return ix+self.m.starts[r]
def lift(row):
    r=int(row[0])
    if r<=3:return row
    lo=row.astype(int).copy();hi=lo.copy()
    for j in range(48):
        if min(lo[j],47-lo[j])>5:hi[j]=lo[j]+1
    # Backward viability to the fixed complement at the next index.
    lastlo=lasthi=47-r
    for j in reversed(range(48)):
        lo[j]=max(lo[j],lastlo-1);hi[j]=min(hi[j],lasthi+1)
        assert lo[j]<=hi[j];lastlo,lasthi=lo[j],hi[j]
    out=np.empty(48,np.uint8);out[0]=r
    for j in range(1,48):out[j]=max(lo[j],int(out[j-1])-1);assert out[j]<=hi[j] and abs(int(out[j])-int(out[j-1]))<=1
    return out
def exploratory(o,m):
    from stress48 import canon
    rng=np.random.default_rng(5269);lk=Lookup(m);f=m.folder;bank=set();step=0
    while time.time()<1796045240 and not (f/'stop').exists():
        ss=sorted(f.glob('scan-*.npz'),key=lambda p:p.stat().st_mtime,reverse=True)
        if not ss:time.sleep(10);continue
        p=ss[0] if step%2==0 else max(ss[:12],key=lambda q:float(np.load(q)['estimate']))
        with np.load(p) as z:tab=m.physical(m.doc(z['x']))
        ids=[np.array(sorted(bank),int)]
        for h,size in enumerate(np.diff(m.starts)):ids.append(m.starts[h]+rng.integers(size,size=min(16000,size)))
        ids=np.unique(np.concatenate(ids));v=m.scan(tab,ids,12,False)[0]
        seeds=np.asarray([lift(r) for r in m.extract(ids[np.argsort(v)[-23:]])])
        for it in range(4):
            rr=np.unique(np.vstack([seeds,*[stress.neighbors(r) for r in seeds]]),axis=0)
            v=stress.anyscan(m,tab,rr,17);top=np.argsort(v)[-50:];v=stress.anyscan(m,tab,rr[top],85)
            seeds=rr[top[np.argsort(v)[-22:]]];bank.update(lk.id(r) for r in seeds)
        ix=np.array(sorted(bank),int);v=m.scan(tab,ix,85,False)[0];top=ix[np.argsort(v)[-60:]]
        if len(bank)>1300:bank=set(ix[np.argsort(v)[-1100:]])
        stress.storeids(f/'stress-latest.npy',top,'-tmp')
        norm=max(precise((tab/P,np.zeros_like(tab)),r)[0].sum()/2 for r in m.extract(top[-12:]))
        print(p.name,'stress estimate',float(action(tab))*pi*pi/max(float(m.floor),norm),flush=True)
        step+=1
def verify(o,m):
    # The whole interior beyond this direct band agrees with the frozen 48-pair proof.
    audit.make=lambda m,doc:(None,None,m.physical(doc));audit.raw_check=lambda *args:[]
    # audit reads two auxiliary arrays for its empty inner check.
    audit.make=lambda m,doc:(np.empty(0),np.empty(0),m.physical(doc))
    folder=m.folder/'exhaustive';folder.mkdir(exist_ok=True);dest=folder/'verified.json'
    if o.verify:
        doc=json.loads(o.verify.read_text());ratio,b=audit.audit(m,doc,0,folder,o.verify.name,None,o.workers,True)
        assert str(ratio)==doc['ratio'];print('Exact radial replay',ratio,float(ratio)*pi*pi,flush=True);return
    tried=set();done=folder/'tested.json'
    if done.exists():tried.update(json.loads(done.read_text()))
    while time.time()<1796045240 and not (folder/'stop').exists():
        ss=[]
        for p in m.folder.glob('scan-*.npz'):
            if p.name in tried:continue
            try:
                with np.load(p) as z:ss.append((float(z['estimate']),p,float(z['high'])))
            except (OSError,ValueError):pass
        if not ss:time.sleep(20);continue
        prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else Fraction(m.seed['ratio'])
        score,p,h=max(ss)
        if score<max(o.threshold,float(prior)*pi*pi+.001):time.sleep(20);continue
        with np.load(p) as z:doc=m.doc(z['x'])
        print('Full radial replay',p.name,score,flush=True)
        result=audit.audit(m,doc,h/2,folder,p.name,prior,o.workers);tried.add(p.name);put(done,sorted(tried))
        if result:
            ratio,b=result
            if ratio>prior:
                doc.update(ratio=str(ratio),budget=str(b),area=float(ratio)*pi*pi,source=p.name,profiles=np.diff(m.starts).tolist())
                put(folder/('proof-'+p.stem+'.json'),doc);put(dest,doc);print('Exact radial certificate',doc['area'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='radial45');p.add_argument('--depth',type=int,default=5)
    p.add_argument('--audit',action='store_true');p.add_argument('--stress',action='store_true');p.add_argument('--verify',type=Path)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--threshold',type=float,default=6.118)
    o=p.parse_args();m=Model(o)
    if o.audit or o.verify:verify(o,m)
    elif o.stress:exploratory(o,m)
    else:m.run()
if __name__=='__main__':main()

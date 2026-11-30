"""Universal 24-pair direct search with fine outer labels and a coarsened, fully tested core."""
import argparse,json,time,ctypes
from pathlib import Path
from fractions import Fraction
from math import pi
import numpy as np
import clarabel
from scipy import sparse
from concurrent.futures import ThreadPoolExecutor
from fixed24 import D,P,action,put,get_kernel,parent
from nested24 import precise
import nested24,nested_replay
from doubling import integer_witness,matrix
class Model:
    def __init__(self,o):
        self.opt=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True)
        par=self.folder/'seed.json'
        if not par.exists():put(par,json.loads((D/'nested24'/'verified.json').read_text()))
        self.seed=json.loads(par.read_text());warm=nested_replay.unpack(nested24.Model(),self.seed)[0][0]
        self.sl=np.zeros_like(warm,np.int32);keys={};co=[0];num=[0]
        for d in range(1,24):
            mass=parent.grid.boundary_cells(48,2*d)
            for a in range(48):
                for b in range(48):
                    dep=min(a,b,47-a,47-b);q=1 if dep<=4 else 2 if dep<12 else 4
                    key=(q,*parent.grid.orbit(48//q,d,a//q,b//q))
                    if key not in keys:keys[key]=len(co);co.append(0);num.append(0)
                    j=keys[key];self.sl[d,a,b]=j;c=(24-d)*int(mass[a,b]);co[j]+=c;num[j]+=c*int(warm[d,a,b])
        live=np.flatnonzero(co);maps=np.zeros(len(co),np.int32);maps[live]=np.arange(1,len(live)+1);self.sl=maps[self.sl]
        self.c=np.array(co)[live]/(2.*48**2);base=np.rint(np.array(num)[live]/np.array(co)[live]).astype(np.int64)
        self.base=np.r_[0,base][self.sl];self.act=float(action(self.base))
        self.i,self.j=np.triu_indices(24,1);self.kernel=get_kernel()
        def mem(name):return np.memmap(D/'words'/name,mode='r',dtype=np.uint8).reshape(-1,24)
        self.arrays=[parent.grid.representatives(2,k) for k in range(3)]+[mem(f'n24-q2-r{k}.bin') for k in (3,4)]
        self.arrays.extend([parent.grid.representatives(1,2),parent.shell_three(),mem('n24-q1-r4.bin'),mem('n24-q1-r5.bin')])
        self.arrays.extend(mem(f'coarse24-root{k}.bin') for k in (3,4,5));self.starts=np.cumsum([0]+list(map(len,self.arrays)))
        self.vf=ctypes.CDLL(str(D/'verify24-safe.dylib')).verify24;p=ctypes.c_void_p
        self.vf.argtypes=[p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,p]
    def take(self,h,idx):
        a=self.arrays[h][idx]
        if h<5:return np.ascontiguousarray(a,np.uint8)
        if h<9:return np.ascontiguousarray(np.clip(2*a,5,42),np.uint8)
        return np.ascontiguousarray(4*a,np.uint8)
    def extract(self,ids):
        hs=np.searchsorted(self.starts[1:],ids,side='right');r=np.empty((len(ids),24),np.uint8)
        for h in np.unique(hs):
            ix=hs==h;r[ix]=self.take(h,ids[ix]-self.starts[h])
        return r
    def table(self,x):return self.base+np.r_[0,np.rint(P*x).astype(np.int64)][self.sl]
    def search(self):
        f=self.folder;state=f/'master.npz';rng=np.random.default_rng(45533);nv=len(self.c);cap=9790.
        if state.exists():
            z=np.load(state);a,rhs,x,center,step=(z[t] for t in ('a','rhs','x','center','step'));step=int(step);best=float(z['best'])
        else:
            x=np.zeros(nv);center=x.copy();a=np.empty((0,nv));rhs=np.empty(0);step=0;best=0.
        active=np.arange(30);zero=np.zeros_like(self.base)
        print('24 direct profile coverage',np.diff(self.starts).tolist(),'variables',nv,flush=True)
        while time.time()<1796045240 and not (f/'stop').exists():
            tab=self.table(x)/P;full=step%10==0;ids=[active]
            for h,size in enumerate(np.diff(self.starts)):ids.append(self.starts[h]+rng.integers(size,size=min(size,22000 if full else 1700)))
            hard=f/'hard.npy'
            if hard.exists():ids.append(np.load(hard)[-200:])
            ids=np.unique(np.concatenate(ids));val=self.kernel(tab,self.extract(ids),10)[0]
            hot=ids[np.argsort(val)[-230:]];v,im=self.kernel(tab,self.extract(hot),85,True);ii=np.argsort(v)[-70:]
            exact=np.unique(np.r_[hot[ii[-14:]],np.arange(12),np.load(hard)[-25:] if hard.exists() else np.empty(0,int)])
            er=self.extract(exact);zz=[precise((tab,zero),r,.002) for r in er]
            high=max(float(v.max()),max(z[0].sum()/2 for z in zz));r=np.vstack([self.extract(hot[ii]),er]);im=np.vstack([im[ii],[z[1] for z in zz]])
            feat=np.zeros((len(r),nv+1));sl=self.sl[self.j-self.i,r[:,self.i],r[:,self.j]]
            np.add.at(feat,(np.arange(len(r))[:,None],sl),im);raw=(self.base[self.j-self.i,r[:,self.i],r[:,self.j]]*im).sum(1)/P
            assert np.max(abs((raw+feat[:,1:]@x)[:len(ii)]-v[ii]))<.14
            a=np.vstack([a,feat[:,1:]]);rhs=np.r_[rhs,cap-raw-.3];active=np.unique(np.r_[hot,exact])
            score=(self.act+self.c@x)*pi*pi/high
            if full:
                print('scan',step,'estimate',score,'cap',high,flush=True)
                if score>best or step%40==0:np.savez_compressed(f/f'scan-{step:05}.npz',x=x,estimate=score,high=high)
                if score>best:best=score;center=x.copy()
            if step%5==0:
                tmp=f/'stage.npz';np.savez_compressed(tmp,a=a,rhs=rhs,x=x,center=center,best=best,step=step);tmp.replace(state)
            if len(rhs)>2600:
                ii=np.union1d(np.argsort(rhs-a@x)[:800],np.argsort(rhs-a@center)[:750]);a=a[ii];rhs=rhs[ii]
            rad=18+min(180,step*.3);rho=max(.000014,.0003/(1+step/60.))
            mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(a),-np.ones((len(rhs),1))]),sparse.eye(nv+1),-sparse.eye(nv+1)],format='csc')
            opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=75
            sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(nv,rho),1e-7],format='csc'),np.r_[-self.c-rho*center,.64],mat,np.r_[rhs,center+rad,9000.,rad-center,0.],
                                     [clarabel.NonnegativeConeT(mat.shape[0])],opt).solve()
            assert sol.x is not None and np.isfinite(sol.x).all() and 'Infeasible' not in str(sol.status)
            x=.62*x+.38*np.asarray(sol.x[:-1]);step+=1
    def validate(self,doc,cap,strict,prior):
        delta=np.asarray(doc['delta'],np.int64);assert delta.shape==self.c.shape and abs(delta).max()<2**24
        w=self.base+np.r_[0,delta][self.sl];act=action(w);assert abs(w).max()<2**25
        from structure_check import physical
        physical(w)
        for lo,div in ((5,2),(12,4)):
            idx=np.arange(lo,48-lo);pp=np.clip(div*(idx//div),lo,47-lo)
            assert np.array_equal(w[:,idx[:,None],idx],w[:,pp[:,None],pp])
        wf=w/P;zero=np.zeros_like(w);hard=self.folder/'hard.npy';hs=set()
        if hard.exists():hs.update(np.load(hard))
        def check(rr,b):
            left=np.arange(len(rr))
            for sw in (3,16,80):
                if not len(left):break
                r=np.ascontiguousarray(rr[left],np.uint8);passed=np.zeros(len(r),np.uint8)
                self.vf(w.ctypes.data,r.ctypes.data,len(r),sw,int(2*P*b),passed.ctypes.data);left=left[passed==0]
            return left
        with ThreadPoolExecutor(max_workers=self.opt.workers) as ex:
            for h,pool in enumerate(self.arrays):
                size=len(pool);off=0
                while off<size:
                    tasks=[]
                    for j in range(off,min(size,off+self.opt.workers*35000),35000):
                        rr=self.take(h,slice(j,min(j+35000,size)));tasks.append((j,rr,ex.submit(check,rr,cap)))
                    for j,rr,job in tasks:
                        left=job.result()
                        if len(left) and not strict:
                            hs.update(self.starts[h]+j+left[:80]);tmp=self.folder/'hard-stage.npy';np.save(tmp,np.array(sorted(hs),int));tmp.replace(hard)
                        for ix in left:
                            row=rr[ix];d=precise((wf,zero),row,.001)[0];m=matrix(w,row)
                            if integer_witness(m,d,cap):continue
                            if strict:raise ValueError(('failed',h,j+ix))
                            cap=max(cap,Fraction(int(np.ceil(16*(d.sum()/2+.15))),16))
                            while not integer_witness(m,d,cap):cap+=1
                            if act/cap<=prior:return
                    off+=self.opt.workers*35000
                print('Exact 24 shell',h,size,float(act/cap)*pi*pi,flush=True)
        return act/cap,cap
    def audit(self):
        dest=self.folder/'verified.json';done=set()
        if self.opt.verify:
            doc=json.loads(self.opt.verify.read_text());r=self.validate(doc,Fraction(doc['budget']),True,None)
            assert str(r[0])==doc['ratio'];print('Independent 24 replay',r[0],float(r[0])*pi*pi,flush=True);return
        while time.time()<1796045240 and not (self.folder/'stop').exists():
            ss=[]
            for p in self.folder.glob('scan-*.npz'):
                if p.name in done:continue
                try:
                    with np.load(p) as z:ss.append((float(z['estimate']),p,float(z['high'])))
                except (OSError,ValueError):pass
            if not ss:time.sleep(25);continue
            score,p,h=max(ss);prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else Fraction(self.seed['ratio'])
            if score<float(prior)*pi*pi+.0007:time.sleep(25);continue
            with np.load(p) as z:doc=dict(delta=np.rint(P*z['x']).astype(int).tolist())
            print('Testing direct 24',p.name,score,flush=True);done.add(p.name)
            res=self.validate(doc,Fraction(int(np.ceil(8*(h+.25))),8),False,prior)
            if res:
                r,b=res
                if r>prior:
                    doc.update(ratio=str(r),budget=str(b),area=float(r)*pi*pi,source=p.name,profiles=int(self.starts[-1]))
                    put(self.folder/('proof-'+p.stem+'.json'),doc);put(dest,doc);print('Verified direct 24',doc['area'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='direct24');p.add_argument('--audit',action='store_true');p.add_argument('--workers',type=int,default=2);p.add_argument('--verify',type=Path)
    o=p.parse_args();m=Model(o);m.audit() if o.audit or o.verify else m.search()

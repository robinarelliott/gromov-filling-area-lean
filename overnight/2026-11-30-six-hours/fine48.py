"""Direct finer distance bins around extremal coordinates of a verified 48-pair form."""
import argparse,ctypes,json,time
from pathlib import Path
from fractions import Fraction
from math import pi
import numpy as np
from fixed24 import D,P,action,put
from VerifyTwentyFourPairTwoGrid import boundary_cells
from nested24 import precise
import radial48 as radial
import strong48 as strong
import stress48 as stress
from sphere_bundle import sphere
def slots(q,dep,n=48):
    b=n*q;ids={};sl=np.zeros((n,b,b),np.int32);co=[0]
    for d in range(1,n):
        mass=boundary_cells(b,q*d)
        for a,t in zip(*np.nonzero(mass)):
            if min(a,t,b-1-a,b-1-t)>dep:continue
            u,v=b-1-a,b-1-t;k=min((d,a,t),(d,t,a),(d,u,v),(d,v,u),(n-d,t,u),(n-d,u,t),(n-d,v,a),(n-d,a,v))
            if k not in ids:ids[k]=len(co);co.append(0)
            i=ids[k];sl[d,a,t]=i;co[i]+=(n-d)*int(mass[a,t])
    return sl,np.asarray(co[1:])/(2.*b*b)
class Model(radial.Model):
    def __init__(self,o):
        self.opt=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True);q=o.q
        path=self.folder/'parent48.json'
        if not path.exists():put(path,json.loads((D/'correct48d3'/'exhaustive'/'verified.json').read_text()))
        self.seed=json.loads(path.read_text())
        par=strong.Strong(argparse.Namespace(depth=3,output='correct48d3'))
        w=strong.make(par,self.seed)[2];self.floor=2*Fraction(self.seed['budget'])
        if q==4 and getattr(o,'parentfine',None):
            # The previous finer-grid direct proof is itself frozen and independently replayable.
            dest=self.folder/'parent-fine.json'
            if not dest.exists():put(dest,json.loads(Path(o.parentfine).read_text()))
            pf=json.loads(dest.read_text());assert pf['parent_ratio']==self.seed['ratio']
            sl,co=slots(2,pf['depth']);w=w.repeat(2,1).repeat(2,2)+np.r_[0,pf['delta']][sl]
            self.floor=2*Fraction(pf['budget'])
        self.base=w.repeat(48*q//w.shape[1],1).repeat(48*q//w.shape[1],2)
        self.seed=dict(self.seed,ratio=str(action(self.base)/self.floor))
        self.parent_budget=self.floor/2;self.deep=[];self.include_parent_hard=False
        self.i,self.j=np.triu_indices(48,1);self.slot,self.coeff=slots(q,o.depth)
        self.pool=[]
        for h in range(o.depth+1):
            p=D/'words'/f'n48-q{q}-r{h}.bin'
            while not p.with_suffix('.complete').exists():time.sleep(5)
            self.pool.append(np.memmap(p,mode='r',dtype=np.uint8).reshape(-1,48))
        self.starts=np.cumsum([0]+list(map(len,self.pool)));self.outer=self
        self.verify_files=(f'fastgram48q{q}.dylib',f'verify48q{q}.dylib')
        self.kernel=ctypes.CDLL(str(D/f'phase48q{q}.dylib')).scan48;p=ctypes.c_void_p
        self.kernel.argtypes=[p,p,ctypes.c_int,ctypes.c_int,p,p,ctypes.c_int]
    def doc(self,x):
        return dict(delta=np.rint(P*x).astype(int).tolist(),outer=[],factors=[],depth=self.opt.depth,q=self.opt.q,parent_ratio=self.seed['ratio'])
    def physical(self,doc):
        assert self.opt.q==doc['q'] and self.opt.depth==doc['depth'] and doc['parent_ratio']==self.seed['ratio']
        delta=np.asarray(doc['delta'],np.int64);assert len(delta)==len(self.coeff) and abs(delta).max()<2**24
        b=self.base+np.r_[0,delta][self.slot];m=self.opt.depth+1;s=slice(m,b.shape[1]-m)
        assert np.array_equal(b[:,s,s],self.base[:,s,s]) and abs(b).max()<2**25
        from structure_check import physical
        physical(b);return b
def canon(r,b):
    n=len(r);a=min(int(r.min()),b-1-int(r.max()));ext=np.r_[r,b-1-r]
    return np.frombuffer(min(ext[(p+s*np.arange(n))%(2*n)].astype(np.uint8).tobytes() for p in np.flatnonzero(ext==a) for s in (-1,1)),np.uint8)
def neighbors(row,q):
    n=len(row);b=n*q;r=canon(row,b).astype(np.int16);root=int(r[0]);loss=q-np.diff(np.r_[r,b-1-root])
    assert min(loss)>=0 and max(loss)<=2*q and sum(loss)==2*root+1
    a,e=np.meshgrid(np.flatnonzero(loss),np.flatnonzero(loss<2*q),indexing='ij');a=a.ravel();e=e.ravel();mask=a!=e;a,e=a[mask],e[mask]
    u=np.tile(loss,(len(a),1));u[np.arange(len(a)),a]-=1;u[np.arange(len(a)),e]+=1
    rr=np.full((len(a),n),root,np.int16);rr[:,1:]=root+np.cumsum(q-u[:,:-1],axis=1)
    return rr[np.all((rr>=root)&(rr<b-root),axis=1)].astype(np.uint8)
def separate(m):
    q=m.opt.q;bins=q*48;folder=m.folder;rng=np.random.default_rng(62772);bank=set();step=0
    def lookup(r):
        rr=canon(r,bins);h=int(rr[0]);a=m.pool[h].view('V48').reshape(-1);key=rr.tobytes()
        i=int(np.searchsorted(a,np.void(key)));assert i<len(a) and bytes(a[i])==key;return m.starts[h]+i
    for row in np.unique(sphere(48,bins)[0],axis=0):
        if min(row.min(),bins-1-row.max())<=m.opt.depth:bank.add(lookup(row))
    while time.time()<1796045240 and not (folder/'stop').exists():
        ss=sorted(folder.glob('scan-*.npz'),key=lambda p:p.stat().st_mtime,reverse=True)
        if not ss:time.sleep(10);continue
        path=ss[0] if step%2==0 else max(ss[:15],key=lambda p:float(np.load(p)['estimate']))
        with np.load(path) as z:b=m.physical(m.doc(z['x']))
        ids=np.unique(np.r_[np.array(sorted(bank),int),*[m.starts[h]+rng.integers(size,size=min(15000,size)) for h,size in enumerate(np.diff(m.starts))]])
        v=m.scan(b,ids,14,False)[0];seeds=m.extract(ids[np.argsort(v)[-22:]])
        for j in range(4):
            rr=np.unique(np.vstack([seeds,*[neighbors(r,q) for r in seeds]]),axis=0);v=stress.anyscan(m,b,rr,15)
            ix=np.argsort(v)[-55:];vv=stress.anyscan(m,b,rr[ix],85);seeds=rr[ix[np.argsort(vv)[-18:]]];bank.update(lookup(r) for r in seeds)
        ids=np.array(sorted(bank),int);v=m.scan(b,ids,80,False)[0];hi=ids[np.argsort(v)[-55:]]
        stress.storeids(folder/'stress-latest.npy',hi,'-tmp');tf=(b/P,np.zeros_like(b))
        n=max(precise(tf,r,.002)[0].sum()/2 for r in m.extract(hi[-12:]))
        if len(bank)>1400:bank=set(ids[np.argsort(v)[-1100:]])
        print(path.name,'stress estimate',float(action(b))*pi*pi/max(float(m.floor),n),flush=True);step+=1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='fine48');p.add_argument('--q',type=int,default=2);p.add_argument('--depth',type=int,default=3)
    p.add_argument('--parentfine',type=Path);p.add_argument('--stress',action='store_true');p.add_argument('--audit',action='store_true')
    p.add_argument('--verify',type=Path);p.add_argument('--workers',type=int,default=3);p.add_argument('--threshold',type=float,default=6.116)
    o=p.parse_args();m=Model(o)
    if o.audit or o.verify:radial.verify(o,m)
    elif o.stress:separate(m)
    else:m.run()

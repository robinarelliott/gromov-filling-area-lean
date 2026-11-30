"""Refine a stronger 24-pair parent at 48 anchors, with a direct outer shell."""
from hybrid48 import Model as Hybrid
import hybrid48,hybrid_replay
import fourier_lift as old
import nested24 as n
import nested_replay as nr
import fourier_replay as fr
from fixed24 import D,P,action,put,cases
from outer48 import Model as Outer
from doubling import design
from fractions import Fraction
from pathlib import Path
from math import pi
import argparse,ctypes,json,time
import numpy as np
# Keep the outer Fourier gates zero from half-bin depth 8 onwards. There the
# entire previous 24-pair certificate applies directly to each parity block.
ACTIVE=8
class Inner(old.Model):
    def __init__(self,source):
        super().__init__()
        self.frozen,self.parent_budget=source
        self.frozen=self.frozen.copy()
        depths=np.minimum(np.arange(48),47-np.arange(48))
        active=np.minimum(depths[:,None],depths[None,:])<ACTIVE
        self.slot[:,~active]=0
        # Renumber exactly the pair variables with physical support in this band.
        co=np.zeros(int(self.slot.max())+1,np.int64)
        for d in range(1,24):np.add.at(co,self.slot[d],(24-d)*old.boundary_cells(48,2*d))
        co[0]=0
        ids=np.flatnonzero(co);renum=np.zeros(len(co),np.int32);renum[ids]=np.arange(1,len(ids)+1)
        self.slot=renum[self.slot];self.coeff=co[ids]/(2.*48**2);self.n=len(ids)
        assert np.all(self.slot[:,8:40,8:40]==0)
        self.gain=np.r_[self.coeff,self.gain[-2*len(old.MODES)*old.T:]]
def config():
    # All coefficient, cost and action calculations use the same shallow gates.
    old.G[np.minimum(np.arange(48),47-np.arange(48))>=ACTIVE]=old.S
    old.SURFACE=old.angular_action()
class Strong(Hybrid):
    def __init__(self,o):
        config()
        self.opt=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True)
        src=self.folder/'parent24.json'
        if not src.exists():put(src,json.loads((n.FOLDER/'verified.json').read_text()))
        parent=json.loads(src.read_text())
        self.parent_budget=Fraction(parent['budget'])
        tab=nr.unpack(n.Model(),parent)[0][0]
        # Preserve the actual integer 24-pair table and its independently replayable parent.
        self.inner=Inner((tab,self.parent_budget))
        self.oldn=len(self.inner.gain)
        # The direct 48 search only needs the enumerator and native scanner.
        ob=object.__new__(Outer);ob.opt=o;ob.folder=self.folder
        ob.slot,ob.coeff=design(48,o.depth);ob.i,ob.j=np.triu_indices(48,1)
        from doubling import rows
        ob.pool=[]
        for k in range(o.depth+1):
            p=D/'words'/f'n48-q1-r{k}.bin'
            ob.pool.append(np.memmap(p,mode='r',dtype=np.uint8).reshape(-1,48) if p.exists() else
                           np.array([r for r in rows(48,k) if min(r)==k],np.uint8))
        ob.starts=np.cumsum([0]+list(map(len,ob.pool)))
        lib=ctypes.CDLL(str(D/'phase48.dylib'));ob.kernel=lib.scan48;v=ctypes.c_void_p
        ob.kernel.argtypes=[v,v,ctypes.c_int,ctypes.c_int,v,v,ctypes.c_int]
        self.outer=ob;self.i,self.j=ob.i,ob.j;self.even=((self.j-self.i)%2)==0
        self.gain=np.r_[self.inner.gain,ob.coeff/2]
        p=cases();first=48962 if o.depth==2 else 48962+len(old.parent.inherited.transition_profiles(old.parent.extra_slots(48,3,4)[0]))
        self.deep=p[first:-519989]
        self.floor=float(self.parent_budget)
    def initial(self):
        warm=self.folder/"warm.npz"
        if warm.exists():return np.load(warm)["x"]
        x=np.zeros(len(self.gain))
        # Transfer the best verified two-band direct endpoint adjustment to
        # the new parent as a numerical starting direction.
        p=D/'outer48d2'/'verified.json'
        if p.exists():
            olddelta=np.array(json.loads(p.read_text())['delta'])/P
            olds,_=design(48,2);table=np.r_[0,olddelta][olds]
            num=np.zeros(len(self.outer.coeff)+1);den=num.copy()
            for d in range(1,48):
                mass=old.boundary_cells(48,d)
                np.add.at(num,self.outer.slot[d],mass*table[d]);np.add.at(den,self.outer.slot[d],mass)
            x[self.oldn:]=.5*num[1:]/den[1:]
        return x
def export(m,x):
    u=old.unpack(x[m.inner.n:m.oldn].reshape(len(old.MODES),2,old.T))[:,:,:old.S,:old.S]
    ev,v=np.linalg.eigh(u)
    fac=np.rint(1024*v*np.sqrt(np.maximum(ev,0))[:,:,None,:]).astype(np.int64)
    return dict(delta=np.rint(P*x[:m.inner.n]).astype(int).tolist(),factors=fac.tolist(),
                outer=np.rint(P*x[m.oldn:]).astype(int).tolist(),depth=m.opt.depth)
def make(m,doc):
    delta=np.asarray(doc['delta'],np.int64);fac=np.asarray(doc['factors'],np.int64)
    assert delta.shape==(m.inner.n,) and int(abs(delta).max())<2**24
    assert fac.shape==(len(old.MODES),2,old.S,old.S) and int(abs(fac).max())<2**22
    w=m.inner.frozen+np.r_[0,delta][m.inner.slot]
    psd=fac@fac.transpose(0,1,3,2)
    total=psd.sum(1);diff=psd[:,0]-psd[:,1]
    den=old.L*1024**2
    assert len(old.MODES)*max(int(abs(old.Q).max()),int(abs(old.C).max()))*int(abs(total).max()+abs(diff).max())*P+den<2**63
    k=(P*np.einsum('kd,kab->dab',old.Q,total)+den//2)//den
    odd=(P*np.einsum('kd,kab->dab',old.C[:,1::2],diff)+den//2)//den
    rg=np.zeros((24,old.S+1,old.S+1),np.int64);og=rg.copy()
    rg[:,:old.S,:old.S]=k;og[:,:old.S,:old.S]=odd
    for a in range(old.S):rg[0,a,a]+=12
    real=np.ascontiguousarray(rg[:,old.G[:,None],old.G])
    big=np.zeros((48,48,48),np.int64);big[::2]=w;big[1::2]=og[:,old.G[:,None],old.G]
    extra=np.asarray(doc['outer'],np.int64);assert extra.shape==(len(m.outer.coeff),)
    assert int(abs(extra).max())<2**24
    big+=np.r_[0,extra][m.outer.slot]
    assert max(int(abs(big).max()),int(abs(real).max()))<2**25
    assert np.array_equal(w[:,8:40,8:40],m.inner.frozen[:,8:40,8:40])
    assert not real[:,8:40,8:40].any() and not big[1::2,8:40,8:40].any()
    return w,real,big
def options():
    p=argparse.ArgumentParser();p.add_argument('--depth',type=int,default=3);p.add_argument('--output',default='strong48d3')
    p.add_argument('--replay-worker',action='store_true');p.add_argument('--verify',type=Path)
    return p.parse_args()
def replay(o,m):
    hybrid_replay.make=make
    old.verify_modes()
    dest=m.folder/'verified.json'
    if o.verify:
        doc=json.loads(o.verify.read_text())
        b=Fraction(doc['budget']);assert b>=m.parent_budget and doc['depth']==o.depth
        ratio,_=hybrid_replay.validate(m,doc,b,True);assert str(ratio)==doc['ratio']
        print('Verified against the nested parent',ratio,float(ratio)*pi*pi,flush=True);return
    tried=set()
    while time.time()<1796045240 and not (m.folder/'stop').exists():
        rec=[]
        for path in m.folder.glob('scan-*.npz'):
            if path in tried:continue
            try:
                with np.load(path) as z:rec.append((float(z['estimate']),path))
            except (OSError,ValueError):pass
        if not rec:time.sleep(15);continue
        score,path=max(rec)
        prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else action(m.inner.frozen)/m.parent_budget
        if score<max(6.098,float(prior)*pi*pi+.0006):
            time.sleep(20);continue
        tried.add(path);z=np.load(path);doc=export(m,z['x'])
        cap=max(m.parent_budget+hybrid_replay.ROUND_CHARGE,Fraction(int(np.ceil(8*(float(z['high'])+.3))),8))
        print('Testing',path.name,score,flush=True)
        result=hybrid_replay.validate(m,doc,cap,False,prior)
        if result:
            ratio,b=result
            if ratio>prior:
                doc.update(ratio=str(ratio),area=float(ratio)*pi*pi,budget=str(b),source=path.name,
                           outer_profiles=int(m.outer.starts[-1]),inner_profiles=len(m.deep))
                put(m.folder/('proof-'+path.stem+'.json'),doc);put(dest,doc)
                print('Verified',doc['area'],flush=True)
if __name__=='__main__':
    o=options();m=Strong(o)
    if o.verify or o.replay_worker:replay(o,m)
    else:m.run()

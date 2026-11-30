"""Jointly fit fine outer distance bins and coarser interior bins, with exhaustive verification by radial band."""
from pathlib import Path
import argparse,ctypes,json,time
from fractions import Fraction
from math import pi
import numpy as np
from fixed24 import D,P,action,put
import fine48,radial48,fine_fixed
from doubling import rows,design
from dense_circle import cells
from structure_check import physical
class Lifted:
    def __init__(self,rows,n):
        self.rows=rows;self.n=n
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        a=self.rows[index];return 2*a+(a<self.n//2).astype(np.uint8)
class Model(fine48.Model):
    def __init__(self,o):
        super().__init__(o);self.fine_count=len(self.coeff);self.unitdepth=o.unitdepth
        su,_=design(48,o.unitdepth)
        dep=np.minimum(np.arange(96),95-np.arange(96));mask=np.minimum(dep[:,None],dep)>o.depth
        # A cell of the finer grid either has its own weight or uses a coarser one.
        # Slots with no boundary area are omitted and remain identically zero.
        broad=su.repeat(2,1).repeat(2,2)*mask
        payoff=np.zeros(int(su.max())+1,np.int64)
        for d in range(1,48):np.add.at(payoff,broad[d],(48-d)*cells(96,2*d))
        payoff[0]=0;live=np.flatnonzero(payoff);rn=np.zeros(len(payoff),np.int32);rn[live]=self.fine_count+np.arange(1,len(live)+1)
        self.slot+=rn[broad];self.coeff=np.r_[self.coeff,payoff[live]/(2.*96**2)]
        self.fine_pools=len(self.pool)
        for h in range((o.depth+1)//2,o.unitdepth+1):
            path=D/'words'/f'n48-q1-r{h}.bin'
            raw=np.memmap(path,np.uint8,'r').reshape(-1,48) if path.exists() else np.asarray([a for a in rows(48,h) if min(a)==h],np.uint8)
            self.pool.append(Lifted(raw,48))
        self.starts=np.cumsum([0]+list(map(len,self.pool)))
    def doc(self,x):
        doc=super().doc(x);doc['unitdepth']=self.unitdepth;return doc
    def physical(self,doc):
        x=np.asarray(doc['delta'],np.int64);assert x.shape==self.coeff.shape and abs(x).max()<2**24
        assert doc['q']==2 and doc['depth']==self.opt.depth and doc['unitdepth']==self.unitdepth and doc['parent_ratio']==self.seed['ratio']
        w=self.base+np.r_[0,x][self.slot];assert abs(w).max()<2**25
        d=doc['depth']+1;grid=np.arange(d,96-d);p=2*(grid//2)+(grid//2<24)
        assert np.array_equal(w[:,grid[:,None],grid],w[:,p[:,None],p])
        e=2*(self.unitdepth+1);assert np.array_equal(w[:,e:-e,e:-e],self.base[:,e:-e,e:-e])
        physical(w);return w
def warm(m):
    state=m.folder/'fixedcap'/'master.npz'
    if state.exists():return
    state.parent.mkdir(exist_ok=True);src=D/'fine48fast';doc=json.loads((src/'exhaustive'/'verified.json').read_text())
    x=np.zeros(len(m.coeff));x[:m.fine_count]=np.array(doc['delta'])/P
    np.savez_compressed(state,x=x,center=x,a=np.empty((0,len(x))),rhs=np.empty(0),step=0,best=0.)
    print('Warm fine bound',doc['area'],'frozen parent',m.seed['area'],'basis',len(x),'shell counts',np.diff(m.starts),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='band48');p.add_argument('--q',type=int,default=2);p.add_argument('--depth',type=int,default=2)
    p.add_argument('--unitdepth',type=int,default=2);p.add_argument('--workers',type=int,default=3);p.add_argument('--padding',type=int,default=3)
    p.add_argument('--audit',action='store_true');p.add_argument('--verify',type=Path);p.add_argument('--threshold',type=float,default=6.12)
    o=p.parse_args();m=Model(o)
    if o.verify or o.audit:radial48.verify(o,m)
    else:warm(m);fine_fixed.go(o,m)

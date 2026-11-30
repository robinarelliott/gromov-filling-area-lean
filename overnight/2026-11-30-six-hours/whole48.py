"""A direct physical 48-pair table on every profile, including the entire central region."""
import argparse,ctypes,json,time
from fractions import Fraction
from math import pi
from pathlib import Path
import numpy as np
import radial48 as rad
import strong_audit as audit
import stress48 as stress
import hybrid48,hybrid_replay
from fixed24 import D,P,action,put
from doubling import rows
from nested24 import precise
from VerifyTwentyFourPairTwoGrid import boundary_cells

GROUPS=([4,8,12,16,20,24,28,32,36,40,44],[8,12,36,40],[12,36])
def family(d,a,b):
    r=min(a,b,47-a,47-b);band=0 if r<4 else 1 if r<8 else 2 if r<12 else 3
    u,v=47-a,47-b
    def code(k):
        if band==0:return k
        if band==1:return k//4
        if band==2:return 0 if k<12 else (1 if k<36 else 2)
        return 0
    candidates=((d,a,b),(d,b,a),(d,u,v),(d,v,u),(48-d,b,u),(48-d,u,b),(48-d,v,a),(48-d,a,v))
    return band,*min((w,code(s),code(t)) for w,s,t in candidates)
class Model(rad.Model):
    def __init__(self,o):
        self.opt=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True)
        seed=self.folder/'seed.json'
        if not seed.exists():put(seed,json.loads((D/'hybrid48d2'/'verified.json').read_text()))
        self.seed=json.loads(seed.read_text())
        warm=hybrid_replay.make(hybrid48.Model(argparse.Namespace(output='hybrid48d2',depth=2)),self.seed)[2]
        self.slot=np.zeros((48,48,48),np.int32);keys={};co=[0];val=[0]
        for d in range(1,48):
            mass=boundary_cells(48,d)
            for a in range(48):
                for b in range(48):
                    key=family(d,a,b)
                    if key not in keys:keys[key]=len(co);co.append(0);val.append(0)
                    s=keys[key];self.slot[d,a,b]=s;z=(48-d)*int(mass[a,b]);co[s]+=z;val[s]+=z*int(warm[d,a,b])
        live=np.flatnonzero(co);rn=np.zeros(len(co),np.int32);rn[live]=np.arange(1,len(live)+1);self.slot=rn[self.slot]
        self.coeff=np.asarray(co)[live]/(2.*48**2);amp=np.rint(np.asarray(val)[live]/np.asarray(co)[live]).astype(np.int64)
        self.base=np.r_[0,amp][self.slot]
        self.floor=2*Fraction(self.seed['budget']);self.parent_budget=Fraction(1);self.deep=[]
        self.i,self.j=np.triu_indices(48,1);self.pool=[]
        for k in range(4):
            path=D/'words'/f'n48-q1-r{k}.bin'
            self.pool.append(np.memmap(path,mode='r',dtype=np.uint8).reshape(-1,48) if path.exists() else np.asarray([r for r in rows(48,k) if min(r)==k],np.uint8))
        for name in ('g48-outer4','g48-central8'):
            path=D/'words'/(name+'.bin')
            while not path.with_suffix('.complete').exists():time.sleep(8)
            self.pool.append(np.memmap(path,mode='r',dtype=np.uint8).reshape(-1,48))
        self.pool.append(np.full((1,48),12,np.uint8));self.starts=np.cumsum([0]+list(map(len,self.pool)))
        self.kernel=ctypes.CDLL(str(D/'phase48.dylib')).scan48;p=ctypes.c_void_p
        self.kernel.argtypes=[p,p,ctypes.c_int,ctypes.c_int,p,p,ctypes.c_int];self.outer=self
    def physical(self,doc):
        delta=np.asarray(doc['delta'],np.int64);assert len(delta)==len(self.coeff) and int(abs(delta).max())<2**24
        w=self.base+np.r_[0,delta][self.slot]
        assert int(abs(w).max())<2**25
        for edges in GROUPS:
            r=edges[0];ind=np.arange(r,48-r);p=np.asarray(edges)[np.searchsorted(edges[1:],ind,side='right')]
            assert np.array_equal(w[:,ind[:,None],ind],w[:,p[:,None],p])
        from structure_check import physical
        physical(w);return w
    def decode_row(self,row):
        dep=int(row[0])
        if dep<4:return row
        edges=next(e for e in GROUPS if e[0]==dep);e=np.asarray(edges)
        group=np.searchsorted(e,row,side='right')-1
        for start in range(e[0],e[1]):
            lo=e[group].copy();hi=e[group+1].copy()-1
            a=b=47-start
            for j in reversed(range(48)):
                lo[j]=max(lo[j],a-1);hi[j]=min(hi[j],b+1);a,b=lo[j],hi[j]
                if a>b:break
            else:
                if not lo[0]<=start<=hi[0]:continue
                out=np.zeros(48,np.uint8);out[0]=start
                for j in range(1,48):out[j]=max(lo[j],int(out[j-1])-1)
                return out
        raise ValueError('projected word has no signed lift')
class Index(stress.Lookup):
    def id(self,row):
        dep=int(min(row.min(),47-row.max()))
        if dep<4:return super().id(row)
        h=4 if dep<8 else 5 if dep<12 else 6
        if h==6:return self.m.starts[6]
        e=np.asarray(GROUPS[h-4]);raw=np.r_[row,47-row]
        p=e[np.searchsorted(e[1:],raw,side='right')].astype(np.uint8)
        key=min(p[(i+s*np.arange(48))%96].tobytes() for i in np.flatnonzero(p==e[0]) for s in (-1,1))
        arr=self.m.pool[h].view('V48').reshape(-1);ix=int(np.searchsorted(arr,np.void(key)));assert ix<len(arr) and bytes(arr[ix])==key
        return self.m.starts[h]+ix
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='whole48');p.add_argument('--stress',action='store_true');p.add_argument('--audit',action='store_true')
    p.add_argument('--verify',type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--threshold',type=float,default=6.115)
    o=p.parse_args();o.depth=11;m=Model(o)
    if o.stress:
        rad.lift=m.decode_row;rad.Lookup=Index;rad.exploratory(o,m)
    elif o.audit or o.verify:
        m.seed=dict(m.seed,ratio='591822619/962297856');rad.verify(o,m)
    else:m.run()
if __name__=='__main__':main()

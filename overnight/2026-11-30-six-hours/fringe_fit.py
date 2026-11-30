"""A finite-support calibration extension checked only on words containing a changed coefficient."""
from pathlib import Path
from types import SimpleNamespace
from fractions import Fraction
import argparse,ctypes,hashlib,json,time
import numpy as np
from fixed24 import D,P,put,action
from fringe_count import orb
from fringe_prepare import prepare
from structure_check import physical
import fine_fixed,radial48
def parents(n,q):
    ans=[]
    for fam in ('correct48d3','fine48fast','band48','correct96','rebased96','physical96','level192'):
        dim=48 if fam in ('correct48d3','fine48fast','band48') else 192 if fam=='level192' else 96
        bins=96 if fam in ('fine48fast','band48') else dim
        if n%dim or (n*q)%bins:continue
        for sub in ('exhaustive','exact','fixedcap',''):
            path=D/fam/sub/'verified.json'
            if path.exists():
                d=json.loads(path.read_text());ans.append((d['area'],fam,d))
    return ans
def table_from(fam,doc):
    if fam=='correct48d3':
        import strong48 as f
        m=f.Strong(SimpleNamespace(depth=3,output=fam));table=f.make(m,doc)[2]
    elif fam in ('fine48fast','band48'):
        if fam=='fine48fast':from fine48 import Model
        else:from bandgrid import Model
        m=Model(SimpleNamespace(q=2,depth=doc['depth'],unitdepth=doc.get('unitdepth',2),output=fam));table=m.physical(doc)
    elif fam=='level192':
        import level192 as f
        m=f.Model(SimpleNamespace(output=fam));table=m.tables(doc,True)[0]
    elif fam=='interior96':
        import interior96 as f,replay96 as v
        m=f.Model(SimpleNamespace(output=fam));table=v.reconstruct(m,doc)[0]
    elif fam=='physical96':
        import physical96 as f
        m=f.Model(SimpleNamespace(output=fam));table=f.exact(m,doc)[0]
    else:
        import level96 as f,replay96 as v
        m=f.Model(SimpleNamespace(output=fam));table=v.reconstruct(m,doc)[0]
    budget=2*Fraction(doc['budget']);assert action(table)/budget==Fraction(doc['ratio'])
    return table,budget
class Model:
    def __init__(self,o):
        n=o.n;q=o.q;b=n*q;self.opt=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True)
        pp=self.folder/'parent.json'
        if not pp.exists():
            _,fam,d=max(parents(n,q),key=lambda z:z[0]);put(pp,dict(family=fam,proof=d))
        info=json.loads(pp.read_text());w,budget=table_from(info['family'],info['proof']);self.seed=info['proof']
        m=n//len(w);mult=b//w.shape[1];self.base=np.zeros((n,b,b),np.int64);self.base[::m]=w.repeat(mult,1).repeat(mult,2)
        self.floor=m*budget;self.parent_budget=self.floor/2;assert action(self.base)/self.floor==Fraction(self.seed['ratio'])
        self.i,self.j=np.triu_indices(n,1);self.outer=self;self.deep=[];self.include_parent_hard=False
        spec,raw=prepare(n,q,o.limit);self.spec_sha=hashlib.sha256(spec.read_bytes()).hexdigest()
        self.slot=np.zeros((n,b,b),np.int32);co=[];self.pairs=[]
        for line in spec.read_text().splitlines():
            d,a,t,cnt=map(int,line.split());self.pairs.append((d,a,t));ix=len(self.pairs);pay=0;u,v=b-1-a,b-1-t
            assert (d,a,t)==orb(n,b,d,a,t)
            for h,l,r in {(d,a,t),(d,t,a),(d,u,v),(d,v,u),(n-d,t,u),(n-d,u,t),(n-d,v,a),(n-d,a,v)}:
                margin=min(q*h-abs(l-r),l+r+1-q*h,2*b-q*h-l-r-1);assert margin>=0 and self.slot[h,l,r]==0
                self.slot[h,l,r]=ix;pay+=(n-h)*(1+int(margin>0))
            co.append(pay)
        self.coeff=np.array(co,float)/(2*b*b)
        rr=np.memmap(raw,np.uint8,'r').reshape(-1,n);self.words=rr;cuts=np.unique(np.searchsorted(rr[:,0],np.arange(b//2+1)));self.starts=cuts;self.pool=[rr[a:z] for a,z in zip(cuts,cuts[1:])];self.separation_period=90 if n==192 or len(rr)>2000000 else 40
        self.verify_name=f'verify{n}'
        if n==48:self.verify_files=(f'fastgram48q{q}.dylib',f'verify48q{q}.dylib');lib=f'phase48q{q}'
        elif n==96 and q==2:self.verify_files=('gram96q2.dylib','verify96q2.dylib');lib='phase96q2'
        elif n==96 and q==1:self.verify_files=('gram96_2048_192.dylib','verify96.dylib');lib='phase96'
        elif n==192:self.verify_files=('fastgram192.dylib','verify192.dylib');lib='phase192'
        else:raise ValueError(n)
        self.kernel=getattr(ctypes.CDLL(str(D/(lib+'.dylib'))),f'scan{n}');p=ctypes.c_void_p;self.kernel.argtypes=[p,p,ctypes.c_int,ctypes.c_int,p,p,ctypes.c_int]
    def extract(self,ids):return np.asarray(self.words[ids],np.uint8)
    def scan(self,table,ids,sweeps,grad):
        r=np.ascontiguousarray(self.extract(ids));w=np.ascontiguousarray(table/P,np.float32);v=np.empty(len(r),np.float32);g=np.empty((len(r),len(self.i)) if grad else 1,np.float32)
        self.kernel(w.ctypes.data,r.ctypes.data,len(r),sweeps,v.ctypes.data,g.ctypes.data,int(grad));return v,g
    def doc(self,x):
        return dict(delta=np.rint(P*x).astype(int).tolist(),outer=[],factors=[],n=self.opt.n,q=self.opt.q,limit=self.opt.limit,spec_sha=self.spec_sha,parent_ratio=self.seed['ratio'])
    def physical(self,doc):
        dx=np.asarray(doc['delta'],np.int64);assert dx.shape==self.coeff.shape and abs(dx).max()<2**24
        assert (doc['n'],doc['q'],doc['limit'],doc['spec_sha'],doc['parent_ratio'])==(self.opt.n,self.opt.q,self.opt.limit,self.spec_sha,self.seed['ratio'])
        b=self.base+np.r_[0,dx][self.slot];assert abs(b).max()<2**25;physical(b);return b
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--n',type=int,required=True);p.add_argument('--q',type=int,default=1);p.add_argument('--limit',type=int,required=True)
    p.add_argument('--padding',type=int,default=3);p.add_argument('--workers',type=int,default=3);p.add_argument('--threshold',type=float,default=6.12);p.add_argument('--audit',action='store_true');p.add_argument('--verify',type=Path)
    o=p.parse_args();m=Model(o)
    print('Parent',m.seed['area'],'dimension',o.n,'variables',len(m.coeff),'complete union',m.starts[-1],flush=True)
    if o.audit or o.verify:radial48.verify(o,m)
    else:fine_fixed.go(o,m)
if __name__=='__main__':main()

"""Use a complete fine-grid 48-pair table on the even differences of a 96-pair calibration."""
import argparse,json,sys,time
import numpy as np
from pathlib import Path
from math import pi
from fractions import Fraction
from fixed24 import D,P,put,action
import level96 as f,replay96 as rp,judge96
from dense_circle import cells
from structure_check import physical
from types import SimpleNamespace
original=f.Model
rebuild=rp.reconstruct
def source(folder):
    dest=folder/'fine-parent.json'
    if not dest.exists():
        while True:
            vv=[]
            for family in ('band48','fine48fast'):
                for sub in ('exhaustive','fixedcap'):
                    p=D/family/sub/'verified.json'
                    if p.is_file():
                        d=json.loads(p.read_text());vv.append((d['area'],family,d))
            if vv:
                a,fam,d=max(vv,key=lambda z:z[0])
                if a>6.12 or time.time()>1796035680:put(dest,dict(family=fam,proof=d));break
            time.sleep(10)
    meta=json.loads(dest.read_text());fam=meta['family'];doc=meta['proof']
    if fam=='band48':
        from bandgrid import Model as Fine
    else:
        from fine48 import Model as Fine
    fine=Fine(SimpleNamespace(output=fam,q=2,depth=doc['depth'],unitdepth=doc.get('unitdepth',2)))
    table=fine.physical(doc);budget=2*Fraction(doc['budget']);assert action(table)/budget==Fraction(doc['ratio'])
    return table,budget,doc
class Model(original):
    def __init__(self,o):
        dst=D/o.output;dst.mkdir(exist_ok=True)
        table,budget,doc=source(dst)
        # The central representative of every coarse bin is an antipodal,
        # step-two lift of each unit-step word. Its restriction inherits the fine proof.
        ix=np.arange(48);p=2*ix+(ix<24);w=table[:,p[:,None],p]
        assert np.array_equal(p[::-1],95-p) and np.max(np.diff(p))<=2
        ss=np.arange(3,93);assert np.array_equal(table[:,ss[:,None],ss],w[:,(ss//2)[:,None],ss//2])
        conventional=f.parent_form
        try:
            f.parent_form=lambda folder:(w,budget);super().__init__(o)
        finally:f.parent_form=conventional
        self.extra=np.zeros((96,96,96),np.int64);self.extra[::2]=table-w.repeat(2,1).repeat(2,2)
        assert not self.extra[:,3:93,3:93].any()
        self.base_action=action(table);self.fine_doc=doc
        assert self.base_action==action(w)+action(self.extra)/2
        self.initial_radius=13.;self.max_radius_increment=43.
    def tables(self,x):
        b,w,k=super().tables(x);b+=self.extra/P;return b,w,k
    def cuts(self,t,r,im,re):
        ff,raw=super().cuts(t,r,im,re)
        if not t:
            i,j=self.ij[0];raw=raw+(self.extra[j-i,r[:,i],r[:,j]]*im).sum(1)/(2*P)
        return ff,raw
    def initial(self):
        ss=list((D/'correct96').glob('scan-*.npz'))
        ss=sorted(ss,key=lambda p:float(np.load(p)['estimate']),reverse=True)[:5]
        return .52*np.mean([np.load(p)['x'] for p in ss],axis=0)
def exact(m,doc):
    b,w,k=rebuild(m,doc);b+=m.extra;assert abs(b).max()<2**25;physical(b)
    return b,w,k
def main():
    if '--verify' in sys.argv or '--audit' in sys.argv:
        if '--audit' in sys.argv:sys.argv.remove('--audit')
        f.Model=Model;rp.reconstruct=exact;judge96.main();return
    p=argparse.ArgumentParser();p.add_argument('--output',default='physical96');p.add_argument('--fixed',action='store_true');o=p.parse_args();m=Model(o)
    if o.fixed:
        import fixed96;fixed96.run(m)
    else:m.run()
if __name__=='__main__':main()

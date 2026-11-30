"""A 96-pair refinement with an additional directly checked projected outer layer."""
from level96 import *
import replay96 as rp
from stress96 import go as stress
from structure_check import physical,mixed
class Radial(Model):
    def __init__(self,o):
        folder=D/o.output;folder.mkdir(exist_ok=True);dest=folder/'parent48.json'
        if not dest.exists():
            while True:
                doc=json.loads((D/'correct48d3'/'exhaustive'/'verified.json').read_text())
                if doc['area']>=6.111 or time.time()>=1796033520:put(dest,doc);break
                time.sleep(15)
        super().__init__(o)
        self.initial_radius=16.;self.max_radius_increment=49.
        prev=self.w96;co=[0];keys={};sl=np.zeros(self.sl96.shape,np.int32)
        def key(d,a,b):
            u,v=95-a,95-b
            def label(y):return y if min(y,95-y)<=3 else 2*(y//2)
            return min((dd,label(s),label(t)) for dd,s,t in ((d,a,b),(d,b,a),(d,u,v),(d,v,u),(96-d,b,u),(96-d,u,b),(96-d,v,a),(96-d,a,v)))
        for d in range(1,96):
            mass=boundary_cells(96,d)
            for a in range(3,93):
                vals=range(3,93) if a in (3,92) else (3,92)
                for b in vals:
                    kk=key(d,a,b)
                    if kk not in keys:keys[kk]=len(co);co.append(0)
                    s=keys[kk];sl[d,a,b]=s;co[s]+=(96-d)*int(mass[a,b])
        live=np.flatnonzero(co);rn=np.zeros(len(co),np.int32);rn[live]=prev+np.arange(1,len(live)+1)
        self.sl96=self.sl96+rn[sl];self.w96=int(self.sl96.max());self.c=np.r_[self.c,np.array(co)[live]/(4.*96**2)]
        p=D/'words'/'radial96-3-3-2.bin'
        while not p.with_suffix('.complete').exists():time.sleep(12)
        self.pools[0].append(np.memmap(p,mode='r',dtype=np.uint8).reshape(-1,96));self.starts[0]=np.cumsum([0]+list(map(len,self.pools[0])))
    def initial(self):
        saved=self.folder/'warm.npz'
        if saved.exists():return np.load(saved)['x']
        ss=list((D/'correct96').glob('scan-*.npz'));ss.sort(key=lambda p:float(np.load(p)['estimate']),reverse=True)
        if not ss:return np.zeros(len(self.c))
        avg=np.mean([np.load(p)['x'] for p in ss[:6]],axis=0);x=np.zeros(len(self.c));x[:len(avg)]=.6*avg
        np.savez_compressed(saved,x=x);return x
def check_structure(m,doc):
    big,w,k=rp.reconstruct(m,doc);physical(big);physical(w);mixed(k)
    s=np.arange(3,93);p=np.where(np.minimum(s,95-s)<=3,s,2*(s//2))
    assert np.array_equal(big[:,s[:,None],s],big[:,p[:,None],p])
    assert np.array_equal(w[:,3:45,3:45],m.parent[:,3:45,3:45]) and not k[:,3:45,3:45].any()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='radial96');ap.add_argument('--stress',action='store_true');ap.add_argument('--audit',action='store_true')
    ap.add_argument('--verify',type=Path);ap.add_argument('--workers',type=int,default=5);ap.add_argument('--threshold',type=float,default=6.125)
    o=ap.parse_args();m=Radial(o)
    if o.stress:stress(m);return
    if not o.audit and not o.verify:m.run();return
    verify_modes();dest=m.folder/'verified.json'
    if o.verify:
        doc=json.loads(o.verify.read_text());check_structure(m,doc);ratio,b=rp.validate(m,doc,Fraction(doc['budget']),True,None,o.workers)
        assert str(ratio)==doc['ratio'];print('Exact projected 96-pair replay',ratio,float(ratio)*pi*pi,flush=True);return
    tries=set()
    while time.time()<1796045240 and not (m.folder/'stop').exists():
        ss=[]
        for p in m.folder.glob('scan-*.npz'):
            if p.name in tries:continue
            try:
                with np.load(p) as z:ss.append((float(z['estimate']),p,float(z['high'])))
            except (OSError,ValueError):pass
        if not ss:time.sleep(20);continue
        score,p,h=max(ss);prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else action(m.parent)/m.budget
        if score<max(o.threshold,float(prior)*pi*pi+.0015):time.sleep(25);continue
        with np.load(p) as z:doc=rp.export(m,z['x'])
        check_structure(m,doc);print('Testing large 96-pair shell',p.name,score,flush=True);tries.add(p.name)
        result=rp.validate(m,doc,max(m.budget+rp.CHARGE,Fraction(int(np.ceil(8*(h+.4))),8)),False,prior,o.workers)
        if result:
            r,b=result
            if r>prior:
                doc.update(ratio=str(r),budget=str(b),area=float(r)*pi*pi,source=p.name,profiles=[int(v[-1]) for v in m.starts])
                put(m.folder/('proof-'+p.stem+'.json'),doc);put(dest,doc);print('Verified large 96-pair form',doc['area'],flush=True)
if __name__=='__main__':main()

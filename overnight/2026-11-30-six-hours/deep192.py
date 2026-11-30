"""Lift the 96-pair certificate with rare direct changes at 192 and inside the 96-pair parity bounds."""
from pathlib import Path
import argparse,shutil,time
import numpy as np
from fixed24 import D
from fringe_count import orb
import level192,fixed192
class Model(level192.Model):
    def __init__(self,o):
        f=D/o.output;f.mkdir(exist_ok=True)
        if not (f/'parent.json').exists():shutil.copyfile(D/'level192next'/'parent.json',f/'parent.json')
        super().__init__(o)
        self.inner_original=self.n0;co=[]
        for n,lim,sl,base,t in [(96,100000,self.sl0,self.n0,1),(192,280000,self.sl1,len(self.c)-self.end,0)]:
            st=D/'words'/f'fringe{n}-q1-c{lim}'
            while not st.with_suffix('.complete').exists():time.sleep(2)
            add=[]
            for line in st.with_suffix('.spec').read_text().splitlines():
                d,a,b,_=map(int,line.split());u,v=n-1-a,n-1-b
                if min(a,b,u,v)<2:continue
                assert orb(n,n,d,a,b)==(d,a,b);ix=base+len(add)+1;pay=0
                for h,l,r in {(d,a,b),(d,b,a),(d,u,v),(d,v,u),(n-d,b,u),(n-d,u,b),(n-d,v,a),(n-d,a,v)}:
                    margin=min(h-abs(l-r),l+r+1-h,2*n-1-h-l-r);assert margin>=0 and sl[h,l,r]==0
                    sl[h,l,r]=ix;pay+=(n-h)*(1+int(margin>0))
                add.append(pay)
            rr=np.memmap(st.with_suffix('.bin'),np.uint8,'r').reshape(-1,n);row=np.searchsorted(rr[:,0],2)
            self.pools[t].append(rr[row:]);self.starts[t]=np.cumsum([0]+list(map(len,self.pools[t])))
            co.append(np.array(add)/((2 if t else 4)*n*n))
            print('Extended',n,'by',len(add),'interior orbits, directly tested on',len(rr)-row,'additional profiles',flush=True)
        self.enumerated_inner_support=self.sl0>self.inner_original;self.c=np.r_[self.c[:self.n0],co[0],self.c[self.n0:],co[1]]
        self.n0+=len(co[0]);self.end+=len(co[0]);self.outer_extra=len(co[1]);self.inner_extra=len(co[0])
    def initial(self):
        ps=sorted((D/'level192next').glob('scan-*.npz'),key=lambda p:float(np.load(p)['estimate']),reverse=True)
        v=np.mean([np.load(p)['x'] for p in ps[:4]],axis=0);i=self.inner_original
        return np.r_[v[:i],np.zeros(self.inner_extra),v[i:],np.zeros(self.outer_extra)]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='level192deep');p.add_argument('--audit',action='store_true');p.add_argument('--verify',type=Path);p.add_argument('--workers',type=int,default=3);o=p.parse_args();m=Model(o)
    m.audit() if o.audit or o.verify else fixed192.fit(m)

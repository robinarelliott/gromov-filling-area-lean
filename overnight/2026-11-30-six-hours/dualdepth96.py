"""Allow independently enumerated rare interior coefficients on both parity levels."""
import argparse,hashlib,sys,time
import numpy as np
from fixed24 import D
from fringe_count import orb
import extended96,level96,judge96
class Model(extended96.Model):
    def __init__(self,o):
        super().__init__(o);self.outer_extra=self.extra;orig=self.w48;co=[]
        stem=D/'words'/'fringe48-q1-c550000'
        while not stem.with_suffix('.complete').exists():time.sleep(2)
        for line in stem.with_suffix('.spec').read_text().splitlines():
            d,a,b,count=map(int,line.split());u,v=47-a,47-b
            if min(a,b,u,v)<3:continue
            assert orb(48,48,d,a,b)==(d,a,b);idx=orig+len(co)+1;pay=0
            for h,l,r in {(d,a,b),(d,b,a),(d,u,v),(d,v,u),(48-d,b,u),(48-d,u,b),(48-d,v,a),(48-d,a,v)}:
                margin=min(h-abs(l-r),l+r+1-h,95-h-l-r);assert margin>=0 and self.sl48[h,l,r]==0
                self.sl48[h,l,r]=idx;pay+=(48-h)*(1+int(margin>0))
            co.append(pay)
        self.extra_inner=len(co);self.w48+=len(co);self.end+=len(co)
        self.enumerated_inner_support=self.sl48>orig
        self.c=np.r_[self.c[:orig],np.array(co)/(2.*48**2),self.c[orig:]]
        self.free_ids=np.r_[np.arange(orig,self.w48),np.arange(len(self.c)-self.outer_extra,len(self.c))]
        rr=np.memmap(stem.with_suffix('.bin'),np.uint8,'r').reshape(-1,48);k=np.searchsorted(rr[:,0],3)
        self.pools[1].append(rr[k:]);self.starts[1]=np.cumsum([0]+list(map(len,self.pools[1])))
        print('Extra direct parity orbits',len(co),'fully enumerated deep 48-words',len(rr)-k,flush=True)
    def expand_original(self,x):
        k=self.w48-self.extra_inner;return np.r_[x[:k],np.zeros(self.extra_inner),x[k:],np.zeros(self.outer_extra)]
if __name__=='__main__':
    if '--audit' in sys.argv or '--verify' in sys.argv:
        if '--audit' in sys.argv:sys.argv.remove('--audit')
        level96.Model=Model;judge96.main()
    else:
        p=argparse.ArgumentParser();p.add_argument('--output',default='dualdepth96');extended96.train(Model(p.parse_args()))

"""A dense full-circle Fourier lift tested on a complete 96-pair outer collar."""
import dense_circle as base
import level192
from doubling import design
from fixed24 import D,P,action,put
from nested24 import precise
from structure_check import physical,mixed
from replay96 import gram as integer_gram
from fractions import Fraction
from math import pi,lcm
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,ctypes,json,time
import numpy as np
class Pool:
    def __init__(self,outer):self.outer=outer
    def __getitem__(self,idx):return self.outer.extract(idx)
class Model(base.Model):
    def __init__(self,o):
        self.opt=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True);self.N=o.anchors;self.m=self.N//96
        assert self.N%96==0
        self.base,self.floor=level192.get_parent(self.folder);self.seed={'ratio':str(action(self.base)/self.floor)}
        self.target_cap=float(self.floor)+2.;self.depth=o.depth
        self.outer=self;self.pool=Pool(self)
        self.panels=[np.memmap(D/'words'/f'n96-q1-r{j}.bin',np.uint8,'r').reshape(-1,96) for j in range(self.depth+1)]
        self.starts=np.cumsum([0]+list(map(len,self.panels)))
        self.sl,self.co=design(96,self.depth);self.na=len(self.co);self.ij=np.triu_indices(96,1)
        self.modes=np.arange(1,25);self.S=self.depth+1;self.G=np.minimum(self.S,np.minimum(np.arange(96),95-np.arange(96)))
        self.A,self.B=np.tril_indices(self.S);self.A,self.B=self.B,self.A;self.T=len(self.A);self.sv=np.where(self.A==self.B,1.,np.sqrt(2))
        self.ix=np.full((self.S+1,self.S+1),self.T,int);self.ix[self.A,self.B]=self.ix[self.B,self.A]=np.arange(self.T)
        self.pair=self.ix[self.G[:,None],self.G];s=np.where(np.arange(96)<48,1,-1)
        self.signs=np.stack([np.ones((96,96),int) if k%2 else s[:,None]*s for k in self.modes])
        q,v,den=zip(*(base.kernel(self.N,int(h)) for h in self.modes));self.denom=den[0];self.sn=np.asarray(v);self.Q=np.asarray(q)[:,::self.m]
        self.an,self.ad=self.pay()
        co=np.array(self.an/self.ad,float)/self.sv;self.c=np.r_[self.co,np.stack([co,-co],axis=1).ravel()]
        p=ctypes.c_void_p;self.fn=ctypes.CDLL(str(D/'mixed96.dylib')).mixed96
        self.fn.argtypes=[p,p,p,ctypes.c_int,ctypes.c_int,p,p,p,ctypes.c_int]
    def extract(self,ids):
        hs=np.searchsorted(self.starts[1:],ids,side='right');rr=np.empty((len(ids),96),np.uint8)
        for h in np.unique(hs):rr[hs==h]=self.panels[h][ids[hs==h]-self.starts[h]]
        return rr
    def pay(self):
        n=self.N;m=self.m;q=n//96;npay=np.zeros((2,n,self.T+1),np.int64);ppay=np.zeros((2,96,self.T+1),np.int64)
        keep=np.flatnonzero(self.G<self.S)
        pair=self.pair[np.ix_(keep,keep)].ravel();osi=self.signs[1][np.ix_(keep,keep)].ravel()
        fine=(q*keep[:,None]+np.arange(q)).ravel()
        delta=abs(fine[:,None]-fine);sig=fine[:,None]+fine+1
        for d in range(1,n):
            z=np.minimum(np.minimum(d-delta,sig-d),2*n-d-sig)
            mass=((z>=0).astype(np.int16)+(z>0)).reshape(len(keep),q,len(keep),q).sum((1,3)).ravel()
            for j,s in enumerate((1,osi)):np.add.at(npay[j,d],pair,(n-d)*mass*s)
            if d%m==0:
                h=d//m;mass=base.cells(96,h)[np.ix_(keep,keep)].astype(np.int64).ravel()
                for j,s in enumerate((1,osi)):np.add.at(ppay[j,h],pair,(96-h)*mass*s)
        d0=2*n*n*m*m*self.denom;d1=4*96**2*self.denom;den=lcm(d0,d1);out=[]
        for j,h in enumerate(self.modes):
            t=int(h%2==0);s=self.sn[j].astype(object)
            out.append((s@npay[t,:,:self.T])*(den//d0)-(s[::m]@ppay[t,:,:self.T])*(den//d1))
        return np.array(out,object),den
    def initial(self):return np.zeros(len(self.c))
    def tables(self,x):
        g=self.unpack(x[self.na:].reshape(24,2,self.T)).sum(1);gg=np.zeros((24,self.S+1,self.S+1))
        gg[:,:self.S,:self.S]=g
        ka=np.einsum('kd,kab->dab',self.Q/(2.*self.denom),gg[:,self.G[:,None],self.G]*self.signs,optimize=True)
        return self.base/P+np.r_[0,x[:self.na]][self.sl],np.ascontiguousarray(ka)
    def scan24(self,w,k,r,sweeps,grad=False):
        w=np.ascontiguousarray(w,np.float32);k=np.ascontiguousarray(k,np.float32);rr=np.ascontiguousarray(r,np.uint8)
        v=np.empty(len(rr),np.float32);shape=(len(rr),4560) if grad else 1;im=np.empty(shape,np.float32);re=np.empty(shape,np.float32)
        self.fn(w.ctypes.data,k.ctypes.data,rr.ctypes.data,len(rr),sweeps,v.ctypes.data,im.ctypes.data,re.ctypes.data,int(grad));return v,im,re
    def cuts(self,r,im,re):
        i,j=self.ij;m=len(r);idx=np.arange(m)[:,None];lag=j-i
        ft=np.zeros((m,self.na+1));np.add.at(ft,(idx,self.sl[lag,r[:,i],r[:,j]]),im)
        raw=(self.base[lag,r[:,i],r[:,j]]*im).sum(1)/P
        slot=self.pair[r[:,i],r[:,j]];diag=self.pair[r,r];ori=self.signs[1][r[:,i],r[:,j]];co=np.zeros((m,24,2,self.T))
        for h,mode in enumerate(self.modes):
            v=np.zeros((m,self.T+1));np.add.at(v,(idx,slot),re*self.Q[h,lag]/(2.*self.denom)*(1 if mode%2 else ori))
            np.add.at(v,(idx,diag),self.Q[h,0]/(4.*self.denom));co[:,h,0]=co[:,h,1]=v[:,:self.T]/self.sv
        return np.c_[ft[:,1:],co.reshape(m,-1)],raw
    def exact(self,doc):
        assert doc['anchors']==self.N
        fa=np.asarray(doc['factors'],np.int64);de=np.asarray(doc['delta'],np.int64);h2=1024**2
        assert fa.shape==(24,2,self.S,self.S) and abs(fa).max()<2**19 and de.shape==(self.na,) and abs(de).max()<2**24
        gr=fa@fa.transpose(0,1,3,2);dif=gr[:,0]-gr[:,1];tot=gr.sum(1)
        action_extra=Fraction(sum(int(a)*int(b) for a,b in zip(self.an.ravel(),dif[:,self.A,self.B].ravel())),self.ad*h2)
        w=self.base+np.r_[0,de][self.sl];k=np.zeros_like(w)
        pos=(self.Q[::2].T.astype(object)@tot[::2].reshape(12,-1)).reshape(96,self.S,self.S)
        neg=(self.Q[1::2].T.astype(object)@tot[1::2].reshape(12,-1)).reshape(96,self.S,self.S)
        aa=np.flatnonzero(self.G<self.S);grp=self.G[aa]
        raw=(pos[:,grp[:,None],grp]+neg[:,grp[:,None],grp]*self.signs[1,aa[:,None],aa])*P;den=2*self.denom*h2
        k[:,aa[:,None],aa]=np.asarray(np.sign(raw)*((abs(raw)+den//2)//den),np.int64)
        k[0,aa,aa]+=48
        assert np.array_equal(w[:,self.S:-self.S,self.S:-self.S],self.base[:,self.S:-self.S,self.S:-self.S]) and not k[:,self.S:-self.S,self.S:-self.S].any()
        physical(w);mixed(k);assert max(abs(w).max(),abs(k).max())<2**25
        return (w,k),action(w)+action_extra
    def validate(self,doc,cap,strict,prior=None):
        (w,k),act=self.exact(doc);cap=max(cap,self.floor) if not strict else cap
        assert cap>=self.floor
        fns=[]
        for name in ('fastmixed96','verifymixed96'):
            fn=ctypes.CDLL(str(D/(name+'.dylib'))).verifymixed96;p=ctypes.c_void_p
            fn.argtypes=[p,p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,p];fns.append(fn)
        def scan(r,b):
            left=np.arange(len(r))
            for fn,sw in ((fns[0],3),(fns[0],16),(fns[1],75)):
                if not len(left):break
                rr=np.ascontiguousarray(r[left],np.uint8);out=np.empty(len(rr),np.uint8)
                fn(w.ctypes.data,k.ctypes.data,rr.ctypes.data,len(rr),sw,int(2*P*b),out.ctypes.data);left=left[out==0]
            return left
        tf=(w/P,k/P);hard=self.folder/'hard.npy';hs=set(np.load(hard)) if hard.exists() else set()
        with ThreadPoolExecutor(max_workers=self.opt.workers) as ex:
            for h,pool in enumerate(self.panels):
                for start in range(0,len(pool),35000*self.opt.workers):
                    jobs=[]
                    for j in range(start,min(len(pool),start+35000*self.opt.workers),35000):
                        rr=np.ascontiguousarray(pool[j:j+35000]);jobs.append((j,rr,ex.submit(scan,rr,cap)))
                    for j,rr,job in jobs:
                        left=job.result()
                        if len(left) and not strict:
                            hs.update(self.starts[h]+j+left[:80]);tmp=self.folder/'hard-stage.npy';np.save(tmp,np.array(sorted(hs),int));tmp.replace(hard)
                        for ix in left:
                            r=rr[ix];dg=precise(tf,r,.001)[0]
                            if integer_gram((w,k),r,dg,2*P*cap):continue
                            if strict:raise ValueError(('failed',h,j+ix))
                            cap=max(cap,Fraction(int(np.ceil(16*(dg.sum()/2+.16))),16))
                            while not integer_gram((w,k),r,dg,2*P*cap):cap+=1
                            if prior and act/cap<=prior:return
                    if not strict and time.time()>=1796045240:return
                print('Dense exact shell',h,len(pool),'area',float(act/cap)*pi*pi,flush=True)
        return act/cap,cap
    def audit(self):
        f=self.folder;dest=f/'verified.json';done=set()
        if self.opt.verify:
            doc=json.loads(self.opt.verify.read_text());r=self.validate(doc,Fraction(doc['budget']),True)
            assert str(r[0])==doc['ratio'];print('Dense 96-parent replay',r[0],float(r[0])*pi*pi,flush=True);return
        while time.time()<1796045240 and not (f/'stop').exists():
            ss=[]
            for p in f.glob('scan-*.npz'):
                if p.name in done:continue
                try:
                    with np.load(p) as z:ss.append((float(z['estimate']),p,float(z['high'])))
                except (OSError,ValueError):pass
            if not ss:time.sleep(20);continue
            score,p,h=max(ss);prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else Fraction(self.seed['ratio'])
            if score<max(6.112,float(prior)*pi*pi+.001):time.sleep(25);continue
            with np.load(p) as z:doc=self.export(z['x'])
            print('Testing',p.name,score,flush=True);done.add(p.name)
            res=self.validate(doc,Fraction(int(np.ceil(8*(h+.3))),8),False,prior)
            if res:
                r,b=res
                if r>prior:
                    doc.update(ratio=str(r),budget=str(b),area=float(r)*pi*pi,source=p.name,profiles=int(self.starts[-1]),depth=self.depth)
                    put(f/('proof-'+p.stem+'.json'),doc);put(dest,doc);print('Exact dense angular certificate',doc['area'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='full384');p.add_argument('--anchors',type=int,default=384)
    p.add_argument('--depth',type=int,default=1);p.add_argument('--audit',action='store_true');p.add_argument('--verify',type=Path);p.add_argument('--workers',type=int,default=3)
    o=p.parse_args();m=Model(o);m.audit() if o.audit or o.verify else m.run()

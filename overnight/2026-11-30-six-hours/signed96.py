"""Interleaved 96-pair calibrations with both angular parities and exact Gaussian cyclic Gram kernels."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import argparse,json,sys
import level96 as f
import replay96 as rp
import judge96
from fixed24 import D,P,action,put
from dense_circle import kernel,cells
from structure_check import physical,mixed
from nested24 import precise
original_model=f.Model
class Model(original_model):
    def __init__(self,o):
        dest=D/o.output;dest.mkdir(exist_ok=True);parent=dest/'parent48.json'
        if not parent.exists():put(parent,json.loads((D/'rebased96'/'parent48.json').read_text()))
        super().__init__(o)
        f.MODES=np.arange(1,49);q,v,dd=zip(*(kernel(96,int(h)) for h in f.MODES));assert len(set(dd))==1
        f.Q=np.array(q)[:,::2];f.C=np.array(v);f.L=dd[0]
        sign=np.where(np.arange(48)<24,1,-1);self.ori=np.stack([np.ones((48,48),int) if h%2 else sign[:,None]*sign for h in f.MODES])
        pay=np.zeros((48,f.T+1),np.int64);pair=f.ix[f.GA[:,None],f.GA]
        for d in range(1,96,2):
            mass=(96-d)*cells(96,d).reshape(48,2,48,2).sum((1,3))
            for h in range(48):np.add.at(pay[h],pair,mass*self.ori[h]*f.C[h,d])
        gain=pay[:,:f.T]/(4.*96**2*f.L*f.sv);self.c=np.r_[self.c[:self.w48],np.stack([gain,-gain],1).ravel(),self.c[-self.w96:]]
        self.end=len(self.c)-self.w96;self.initial_radius=12.;self.max_radius_increment=45.
    def initial(self):
        files=sorted((D/'rebased96').glob('scan-*.npz'),key=lambda p:float(np.load(p)['estimate']),reverse=True)
        if not files:return np.zeros(len(self.c))
        x=np.mean([np.load(p)['x'] for p in files[:5]],0)
        co=np.zeros((48,2,f.T));co[::2]=x[self.w48:-self.w96].reshape(24,2,f.T)
        return np.r_[x[:self.w48],co.ravel(),x[-self.w96:]]
    def tables(self,x):
        w=self.parent/P+np.r_[0,x[:self.w48]][self.sl48]
        g=f.unpack(x[self.w48:self.end].reshape(48,2,f.T))
        t=(g[:,0]+g[:,1])[:,f.GA[:,None],f.GA]*self.ori;df=(g[:,0]-g[:,1])[:,f.GA[:,None],f.GA]*self.ori
        k=np.einsum('hd,hab->dab',f.Q/f.L,t,optimize=True);odd=np.einsum('hd,hab->dab',f.C[:,1::2]/f.L,df,optimize=True)
        b=np.zeros((96,96,96));b[::2]=w.repeat(2,1).repeat(2,2);b[1::2]=odd.repeat(2,1).repeat(2,2);b+=np.r_[0,x[self.end:]][self.sl96]
        return b,w,k
    def cuts(self,t,r,im,re):
        phi,raw=super().cuts(t,r,im,re);i,j=self.ij[t];d=j-i
        if t:a=r[:,i];b=r[:,j];mult=re;weight=f.Q[:,d]/f.L
        else:
            odd=d%2==1;a=r[:,i[odd]]//2;b=r[:,j[odd]]//2;mult=im[:,odd];weight=f.C[:,d[odd]]/f.L
        slots=f.ix[f.GA[a],f.GA[b]];sg=self.ori[1,a,b];idx=np.arange(len(r))[:,None];sf=phi[:,self.w48:self.end].reshape(len(r),48,2,f.T)
        # Only the opposite-half pairs differ from the unsigned features.
        for h in range(1,48,2):
            add=np.zeros((len(r),f.T+1));np.add.at(add,(idx,slots),mult*(sg-1)*weight[h])
            diff=add[:,:f.T]/f.sv*(1 if t else .5);sf[:,h,0]+=diff;sf[:,h,1]+=diff if t else -diff
        return phi,raw
def exact(m,doc):
    de=np.asarray(doc['delta'],np.int64);out=np.asarray(doc['outer'],np.int64);fa=np.asarray(doc['factors'],np.int64)
    assert de.shape==(m.w48,) and out.shape==(m.w96,) and fa.shape==(48,2,f.S,f.S)
    assert max(abs(de).max(),abs(out).max())<2**24 and abs(fa).max()<2**22
    gr=fa@fa.transpose(0,1,3,2);tt=gr.sum(1);df=gr[:,0]-gr[:,1];den=f.L*f.H*f.H
    def realtab(q,g):
        pos=q[::2].T.astype(object)@g[::2].reshape(24,-1);alt=q[1::2].T.astype(object)@g[1::2].reshape(24,-1)
        z=np.zeros((48,f.S+1,f.S+1),dtype=object);u=z.copy()
        z[:,:f.S,:f.S]=pos.reshape(48,f.S,f.S);u[:,:f.S,:f.S]=alt.reshape(48,f.S,f.S)
        raw=(z[:,f.GA[:,None],f.GA]+u[:,f.GA[:,None],f.GA]*m.ori[1])*P
        return np.asarray(np.sign(raw)*((abs(raw)+den//2)//den),np.int64)
    w=m.parent+np.r_[0,de][m.sl48];k=realtab(f.Q,tt);odd=realtab(f.C[:,1::2],df)
    live=np.flatnonzero(f.GA<f.S);k[0,live,live]+=24
    b=np.zeros((96,96,96),np.int64);b[::2]=w.repeat(2,1).repeat(2,2);b[1::2]=odd.repeat(2,1).repeat(2,2);b+=np.r_[0,out][m.sl96]
    assert np.array_equal(w[:,3:45,3:45],m.parent[:,3:45,3:45]) and not k[:,3:45,3:45].any() and max(abs(k).max(),abs(b).max())<2**25
    physical(w);physical(b);mixed(k);return b,w,k
def verify_kernel():
    # Each parity block is the real Gram of (c,s) on one parity and (-s,c)
    # on the other, averaged over cyclic translates. Check every entry explicitly.
    n=96;j=np.arange(2*n)
    co=np.rint(256*np.cos(np.pi*np.arange(n)/n)).astype(np.int64);si=np.rint(256*np.sin(np.pi*np.arange(n)/n)).astype(np.int64)
    for h in range(1,49):
        c=np.r_[co,-co][h*j%(2*n)];s=np.r_[si,-si][h*j%(2*n)]
        for d in range(96):
            r=(j+d)%(2*n)
            if d%2:assert int(c@s[r]-s@c[r])==f.C[h-1,d]
            else:assert int(c@c[r]+s@s[r])==f.Q[h-1,d//2]
def main():
    if '--audit' in sys.argv or '--verify' in sys.argv:
        if '--audit' in sys.argv:sys.argv.remove('--audit')
        f.Model=Model;f.verify_modes=verify_kernel;rp.reconstruct=exact;judge96.main();return
    p=argparse.ArgumentParser();p.add_argument('--output',default='signed96');p.add_argument('--mix',action='store_true');p.add_argument('--stress',action='store_true')
    o=p.parse_args();m=Model(o)
    if o.mix:
        import mix96;mix96.run(m)
    elif o.stress:
        import stress96;stress96.reconstruct=exact;stress96.go(m)
    else:m.run()
if __name__=='__main__':main()

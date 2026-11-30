"""Minimize the worst tested signed norm at fixed boundary action, with hemisphere tangent cuts."""
import argparse,time
from pathlib import Path
from math import pi
import numpy as np
import clarabel
from scipy import sparse
from fixed24 import D,P,action
from nested24 import precise
from whole48 import Model as Whole
from direct24 import Model as Direct
def sphere(n,bins):
    alpha=pi*np.arange(n)/n;i,j=np.triu_indices(n,1)
    # Equal-area height coordinates, supplemented near the equator and pole.
    z=np.unique(np.r_[np.linspace(.00001,.99999,85),np.geomspace(.000001,.12,26),1-np.geomspace(.00001,.03,12)])
    z,off=np.meshgrid(z,np.linspace(.0002,.4998,15)*pi/n,indexing='ij')
    z=z.ravel()[:,None];off=off.ravel()[:,None];c=np.sqrt(1-z*z)*np.cos(off-alpha)
    r=np.clip(np.floor(bins*(.5+np.arcsin(c)/pi)),0,bins-1).astype(np.uint8)
    sl=np.sqrt(1-c*c);det=z*np.sin(alpha[j]-alpha[i])/(sl[:,i]*sl[:,j])
    assert np.isfinite(det).all() and np.max(abs(det))<1.00001
    return r,det
def features(slot,r,g):
    n=r.shape[1];i,j=np.triu_indices(n,1);a=np.zeros((len(r),int(slot.max())+1))
    np.add.at(a,(np.arange(len(r))[:,None],slot[j-i,r[:,i],r[:,j]]),g)
    return a[:,1:]
class Bundle:
    def __init__(self,o):
        self.o=o;self.n=o.n
        if o.n==48:
            o.depth=11;self.m=Whole(o);self.c=self.m.coeff;self.slot=self.m.slot
        else:
            self.m=Direct(o);self.c=self.m.c;self.slot=self.m.sl
        self.base=self.m.base;self.ix=self.m.starts
        self.r,self.g=sphere(self.n,48)
        self.hf=features(self.slot,self.r,self.g);self.sphere=np.unique(self.r,axis=0)
        self.f=self.m.folder;self.basex=np.zeros(len(self.c)+1);self.basex[self.slot.ravel()]=self.base.ravel()/P;self.basex=self.basex[1:]
        assert abs(self.basex@self.c-float(action(self.base)))<1.e-8
    def scan(self,w,r,sweeps,grad):
        if self.n==24:return self.m.kernel(w,r,sweeps,grad)
        rr=np.ascontiguousarray(r,np.uint8);tab=np.ascontiguousarray(w,np.float32);v=np.empty(len(rr),np.float32)
        g=np.empty((len(rr),1128) if grad else 1,np.float32);self.m.kernel(tab.ctypes.data,rr.ctypes.data,len(rr),sweeps,v.ctypes.data,g.ctypes.data,int(grad))
        return v,g
    def run(self):
        m=self.m;nv=len(self.c);rng=np.random.default_rng(64324+self.n);work=self.f/'bundle';work.mkdir(exist_ok=True);state=work/'state.npz'
        action0=float(action(self.base));active=np.arange(45);zero=np.zeros_like(self.base)
        if state.exists():
            z=np.load(state);a,x,center,step,rad,record=(z[t] for t in ('a','x','center','step','rad','record'));step=int(step);rad=float(rad);record=float(record)
        else:
            src=max(self.f.glob('scan-*.npz'),key=lambda p:float(np.load(p)['estimate']))
            x=self.basex+np.load(src)['x'];x*=action0/(self.c@x);center=x.copy();a=np.empty((0,nv));step=0;rad=28.;record=np.inf
        print('Fixed-action bundle',self.n,'geometric tangent cuts',len(self.r),'distinct hemisphere rows',len(self.sphere),flush=True)
        # The full geometric initial family is small, and retaining its near-binding
        # rows prevents loss of the boundary integration constraint during pruning.
        while time.time()<1796045240 and not (work/'stop').exists():
            w=np.r_[0,x][self.slot];full=step%9==0
            ids=[active]
            for h,size in enumerate(np.diff(self.ix)):
                le=min(size,38000 if full else 3200);ids.append(self.ix[h]+rng.integers(size,size=le))
            for p in [self.f/'hard.npy',self.f/'stress-latest.npy',self.f/'exhaustive'/'difficult.npy']:
                if p.exists():ids.append(np.load(p)[-150:])
            ids=np.unique(np.concatenate(ids));rr=m.extract(ids)
            v=self.scan(w,rr,10,False)[0];top=np.argsort(v)[-180:];hot=ids[top]
            vs=self.scan(w,self.sphere,17,False)[0];spherehot=np.argsort(vs)[-90:]
            r=np.vstack([rr[top],self.sphere[spherehot]]);v,g=self.scan(w,r,90,True);ii=np.argsort(v)[-70:]
            exact=np.unique(np.r_[ii[-16:],180+np.argsort(v[180:])[-8:]])
            z=[precise((w,zero),row,.002) for row in r[exact]]
            high=max(float(v.max()),max(t[0].sum()/2 for t in z));f1=features(self.slot,r[ii],g[ii]);f2=features(self.slot,r[exact],np.array([t[1] for t in z]))
            assert np.max(abs(f1@x-v[ii]))<.12
            a=np.vstack([a,f1,f2]);active=np.unique(np.r_[hot,rng.choice(active,min(len(active),120),replace=False)])
            if full:
                score=action0*pi*pi/high
                print('iteration',step,'estimate',score,'norm',high,'radius',rad,flush=True)
                if high<record-.05 or step%45==0:
                    temp=self.f/'bundle-candidate.npz';np.savez_compressed(temp,x=x-self.basex,high=high,estimate=score)
                    temp.replace(self.f/f'scan-{80000+step:05}.npz')
                if high<record-.08:record=high;center=x.copy();rad=min(140.,rad*1.1)
                elif high>record+12:rad=max(2.,rad*.72);x=center.copy()
                else:rad=min(140.,rad*1.04)
            if step%5==0:
                tmp=work/'pending.npz';np.savez_compressed(tmp,a=a,x=x,center=center,step=step,rad=rad,record=record);tmp.replace(state)
            if len(a)>2600:
                keep=np.union1d(np.argsort(a@x)[-900:],np.argsort(a@center)[-850:]);a=a[keep]
            hs=np.union1d(np.argsort(self.hf@x)[-180:],np.argsort(self.hf@center)[-180:])
            A=np.vstack([a,self.hf[hs]]);scale=max(1.,abs(center).max()/350.)
            # The last variable is the norm, represented about the current record.
            lin=sparse.hstack([sparse.csr_matrix(A),-np.ones((len(A),1))])
            mat=sparse.vstack([sparse.csr_matrix(np.r_[self.c,0.][None]),lin,sparse.eye(nv+1),-sparse.eye(nv+1)],format='csc')
            rho=max(.00012,.0015/(1+step/75.));opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=80
            sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(nv,rho),1e-8],format='csc'),
                np.r_[-rho*center,1.],mat,np.r_[action0,np.full(len(A),record),center+rad*scale,15000.,rad*scale-center,15000.],
                [clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(A)+2*(nv+1))],opt).solve()
            assert sol.x is not None and np.isfinite(sol.x).all() and 'Infeasible' not in str(sol.status),sol.status
            x=.52*x+.48*np.array(sol.x[:-1]);assert abs(self.c@x-action0)<.01
            step+=1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,required=True);p.add_argument('--output',required=True);o=p.parse_args();Bundle(o).run()

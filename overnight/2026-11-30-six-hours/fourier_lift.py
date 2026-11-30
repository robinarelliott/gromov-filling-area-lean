"""48-anchor interleaving via separable real positive-semidefinite allowances."""
from fixed24 import D,P,N,design,cases,get_kernel,action,weights,parent,put
import ctypes, json, time, argparse
from pathlib import Path
from fractions import Fraction
from math import pi
from scipy import sparse
from scipy.linalg import cho_solve,cholesky
import clarabel
import numpy as np
from VerifyTwentyFourPair6017 import tighten_diagonal
from VerifyTwentyFourPairTwoGrid import boundary_cells
FOLDER=D/'fourier48'
FOLDER.mkdir(exist_ok=True)
I,J=np.triu_indices(24,1)
# Group endpoints by distance to the nearest end of the interval. There is
# no new term in the inherited central band. Labels above 7 use coarse bins.
G=np.searchsorted([0,1,3,5,7,11],np.minimum(np.arange(48),47-np.arange(48)),side='left')
S=int(max(G))
MODES=np.arange(1,24,2)
L=65536
Q=np.rint(L*np.cos(np.outer(MODES,np.arange(24)*pi/24))).astype(np.int64)
Q[:,0]+=48
C=np.rint(L*np.sin(np.outer(MODES,np.arange(48)*pi/48))).astype(np.int64)
assert np.array_equal(C[:,1::2],C[:,1::2][:,::-1])
# Packed upper triangle in Clarabel's column-major svec order.
A,B=np.tril_indices(S);A,B=B,A
T=len(A)
sv=np.where(A==B,1.,np.sqrt(2))
index=np.zeros((S+1,S+1),int);index.fill(T);index[A,B]=index[B,A]=np.arange(T)
def unpack(v):
    m=np.zeros(v.shape[:-1]+(S+1,S+1),float)
    m[...,A,B]=m[...,B,A]=v/sv
    return m
def bareiss_positive(matrix):
    a=[[int(x) for x in row] for row in matrix]
    prev=1
    for k in range(len(a)):
        p=a[k][k]
        if p<=0:return False
        for i in range(k+1,len(a)):
            for j in range(i,len(a)):
                t=a[i][j]*p-a[i][k]*a[k][j]
                quot,rem=divmod(t,prev)
                assert not rem
                a[i][j]=a[j][i]=quot
        prev=p
    return True
def verify_modes():
    d=np.arange(24)[None,:]-np.arange(24)[:,None]
    for q,c in zip(Q,C):
        # Same signed odd-gap kernel as for i<j, including negative gaps.
        lag=2*d+1
        cq=np.sign(lag)*c[abs(lag)]
        kq=q[abs(d)]
        assert bareiss_positive(np.block([[kq,cq],[cq.T,kq]]))
def angular_action():
    result=np.zeros((len(MODES),T),np.int64)
    for d in range(1,48,2):
        mass=(48-d)*boundary_cells(48,d)
        for k in range(len(MODES)):
            np.add.at(result[k],index[G[:,None],G][index[G[:,None],G]<T],
                      C[k,d]*mass[index[G[:,None],G]<T])
    return result
SURFACE=angular_action()
class Model:
    def __init__(self):
        self.slot,self.coeff=design()
        self.frozen=weights()
        self.n=len(self.coeff)
        s=SURFACE/(4.*48**2*L*sv)
        self.gain=np.r_[self.coeff,np.stack([s,-s],axis=1).ravel()]
        self.kern=ctypes.CDLL(str(D/'mixed24.dylib'))
        p=ctypes.c_void_p
        self.kern.mixed.argtypes=[p,p,p,ctypes.c_int,ctypes.c_int,p,p,p,ctypes.c_int]
    def tables(self,x):
        w=self.frozen/P+np.r_[0,x[:self.n]][self.slot]
        cones=x[self.n:].reshape(len(MODES),2,T)
        bulk=unpack(cones.sum(1))
        ks=np.einsum('kd,kab->dab',Q/L,bulk,optimize=True)
        return np.ascontiguousarray(w),np.ascontiguousarray(ks[:,G[:,None],G])
    def scan(self,w,k,rows,sweeps,grad=False):
        t=np.ascontiguousarray(w,np.float32);real=np.ascontiguousarray(k,np.float32)
        r=np.ascontiguousarray(rows,np.uint8)
        val=np.empty(len(r),np.float32);size=(len(r),276) if grad else 1
        imag=np.empty(size,np.float32);re=np.empty(size,np.float32)
        arr=lambda a:a.ctypes.data
        self.kern.mixed(arr(t),arr(real),arr(r),len(r),sweeps,arr(val),arr(imag),arr(re),int(grad))
        return val,imag,re
    def cuts(self,rows,imag,re):
        m=len(rows)
        phi=np.zeros((m,self.n+1))
        np.add.at(phi,(np.arange(m)[:,None],self.slot[J-I,rows[:,I],rows[:,J]]),imag)
        raw=(self.frozen[J-I,rows[:,I],rows[:,J]]*imag).sum(1)/P
        lookup=index[G[rows[:,I]],G[rows[:,J]]]
        dg=index[G[rows],G[rows]]
        features=np.zeros((m,len(MODES),T))
        for k in range(len(MODES)):
            part=np.zeros((m,T+1))
            np.add.at(part,(np.arange(m)[:,None],lookup),re*(Q[k,J-I]/L))
            np.add.at(part,(np.arange(m)[:,None],dg),.5*Q[k,0]/L)
            features[:,k]=part[:,:T]/sv
        # The same positive envelope controls either sign of the cross kernel.
        return np.c_[phi[:,1:],np.repeat(features[:,:,None],2,axis=2).reshape(m,-1)],raw
def precise(w,real,r,sm=.002):
    h=np.zeros((24,24),complex)
    h[I,J]=real[J-I,r[I],r[J]]-1j*w[J-I,r[I],r[J]]
    h[J,I]=h[I,J].conj();h[np.diag_indices(24)]=real[0,r,r]
    d=tighten_diagonal(h,np.sum(abs(h),axis=1),sm=sm)
    z=cho_solve((cholesky(np.diag(d)-h,lower=True),True),np.eye(24))
    inv=1/np.sqrt(z.diagonal().real);z*=inv[:,None]*inv
    return d,-z[I,J].imag,z[I,J].real
def search():
    m=Model();pool=cases();rng=np.random.default_rng(3323)
    n=len(m.gain);base_action=float(action(m.frozen));cap=float(parent.BUDGET)+2
    state=FOLDER/'master.npz'
    if state.exists():
        z=np.load(state);a,rhs,x,center,active,step=(z[k] for k in ('a','rhs','x','center','active','step'))
        step=int(step);best=float(z['best'])
    else:
        a=np.zeros((0,n));rhs=np.empty(0);center=np.zeros(n);x=center.copy()
        active=np.arange(100);step=0;best=0.
    pinned=set(range(36))
    finish=1796045240
    while time.time()<finish:
        w,k=m.tables(x)
        full=step%15==0
        if full:ids=np.arange(len(pool))
        else:ids=np.unique(np.r_[active,rng.choice(len(pool),5500,replace=False),
                                     rng.integers(0,60000,1300),rng.integers(60000,130000,500)])
        val=m.scan(w,k,pool[ids],9 if full else 16)[0]
        hot=ids[np.argsort(val)[-400:]]
        if (FOLDER/'difficult.npy').exists():pinned.update(map(int,np.load(FOLDER/'difficult.npy')))
        exact=np.array(sorted(pinned) if len(pinned)<=130 else rng.choice(sorted(pinned),130,replace=False))
        val,im,re=m.scan(w,k,pool[hot],70,True)
        take=np.argsort(val)[-80:]
        pp=pool[hot[take]];im=im[take];re=re[take]
        truevals=[]
        zz=[precise(w,k,pool[h]) for h in exact]
        truevals=[d.sum()/2 for d,_,_ in zz]
        pp=np.vstack([pp,pool[exact]])
        im=np.vstack([im,[z[1] for z in zz]])
        re=np.vstack([re,[z[2] for z in zz]])
        feat,raw=m.cuts(pp,im,re)
        # Direct dot and correlation evaluation must encode exactly the same envelope.
        assert np.max(abs((raw+feat@x)[:len(take)]-val[take])) < .08
        a=np.vstack([a,feat]);rhs=np.r_[rhs,cap-raw-.35]
        high=max(float(val.max()),max(truevals))
        score=(base_action+m.gain@x)*pi*pi/max(high,float(parent.BUDGET))
        if full:
            print('scan',step,score,'norm',high,'cone action',(m.gain[m.n:]@x[m.n:]),flush=True)
            if score>best or step%60==0:
                np.savez_compressed(FOLDER/f'scan-{step:05}.npz',x=x,estimate=score,high=high,hot=hot)
                if score>best:best=score;center=x.copy()
        active=np.unique(np.r_[hot,exact,rng.choice(active,min(300,len(active)),replace=False)])
        if step%5==0:
            temp=FOLDER/'stage.npz';np.savez_compressed(temp,a=a,rhs=rhs,x=x,center=center,active=active,step=step,best=best)
            temp.replace(state)
        # Each PSD variable uses an exact rank decomposition when the candidate
        # is exported. No SDP solver output is trusted by the verifier.
        boxes=np.r_[np.full(m.n,min(600.,140+step)),np.full(n-m.n,min(400.,60+step))]
        mat=sparse.vstack([sparse.csr_matrix(a),sparse.eye(n),-sparse.eye(n),
                            -sparse.eye(n,format='csr')[m.n:]],format='csc')
        cones=[clarabel.NonnegativeConeT(len(rhs)+2*n)]+[clarabel.PSDTriangleConeT(S) for _ in range(2*len(MODES))]
        rho=max(.00004,.0006/(1+step/38))
        settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1
        settings.max_iter=65
        sol=clarabel.DefaultSolver(sparse.eye(n,format='csc')*rho,-m.gain-rho*center,
            mat,np.r_[rhs,boxes,boxes,np.zeros(n-m.n)],cones,settings).solve()
        if sol.x is None or not np.isfinite(sol.x).all():raise ValueError(sol.status)
        x=.67*x+.33*np.asarray(sol.x)
        if len(rhs)>1700:
            keep=np.argsort(rhs-a@x)[:750];a=a[keep];rhs=rhs[keep]
        step+=1
if __name__=='__main__':
    search()

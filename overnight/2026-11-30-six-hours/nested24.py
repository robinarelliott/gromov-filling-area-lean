"""Twelve-anchor semidefinite interleaving inside the 24-anchor fine grid."""
from fixed24 import D,P,weights,action,cases,parent,put
from fourier_lift import bareiss_positive
from scipy import sparse
from scipy.linalg import cholesky,cho_solve
from VerifyTwentyFourPair6017 import tighten_diagonal
from VerifyTwentyFourPairTwoGrid import boundary_cells
from pathlib import Path
import numpy as np
import clarabel, ctypes, time, json
from math import pi
FOLDER=D/'nested24'
FOLDER.mkdir(exist_ok=True)
L=65536; H=1024
# Even k uses gates odd under antipodal complementation. Odd k uses even gates.
MODES=np.arange(1,13)
Q=np.rint(L*np.cos(np.outer(MODES,np.arange(12)*pi/12))).astype(np.int64); Q[:,0]+=24
C=np.rint(L*np.sin(np.outer(MODES,np.arange(24)*pi/24))).astype(np.int64)
S=4
GA=np.clip((np.minimum(np.arange(24),23-np.arange(24))-4)//2,0,S-1)
GA[(np.arange(24)<4)|(np.arange(24)>19)]=S
SIGN=np.where(np.arange(24)<12,1,-1)
A,B=np.tril_indices(S);A,B=B,A;T=len(A);sv=np.where(A==B,1.,np.sqrt(2))
index=np.full((S+1,S+1),T,int);index[A,B]=index[B,A]=np.arange(T)
def unpack(v):
    z=np.zeros(v.shape[:-1]+(S+1,S+1));z[...,A,B]=z[...,B,A]=v/sv
    return z
def mode_proof():
    d=np.arange(12)[None,:]-np.arange(12)[:,None];lag=2*d+1
    for q,c in zip(Q,C):
        qs=q[abs(d)];cs=np.sign(lag)*c[abs(lag)]
        assert bareiss_positive(np.block([[qs,cs],[cs.T,qs]]))
def make_slots():
    ids={};c=[0];sl=np.zeros((24,48,48),np.int32)
    z=np.arange(48)
    for d in range(1,24):
        mass=boundary_cells(48,2*d)
        for a in z:
            for b in z:
                depth=min(a,b,47-a,47-b)
                if depth>=8 and d%2:continue
                div=1 if depth<=2 or (depth==3 and min(d,24-d)<=4) else 2
                key=(div,*parent.grid.orbit(48//div,d,a//div,b//div))
                if key not in ids:ids[key]=len(c);c.append(0)
                s=ids[key];sl[d,a,b]=s;c[s]+=(24-d)*int(mass[a,b])
    live=np.flatnonzero(c);mapping=np.zeros(len(c),np.int32);mapping[live]=np.arange(1,len(live)+1)
    return mapping[sl], np.asarray(c)[live]/(2.*48**2)
def pool_pair():
    p24=cases()[:-519989]
    p12=np.memmap(D/'core12.bin',dtype=np.uint8,mode='r').reshape(-1,12)
    return p24,p12
class Model:
    def __init__(self):
        self.frozen=weights()
        self.old=self.frozen.copy()
        self.frozen[1::2,8:40,8:40]=0
        self.slot,coeff=make_slots();self.n=len(coeff)
        self.idx=np.triu_indices(24,1),np.triu_indices(12,1)
        self.slots=[self.slot,self.slot[::2,::2,::2]]
        self.base=[self.frozen,self.frozen[::2,::2,::2]]
        self.orient=[]
        for k in MODES:
            sig=np.ones(24,int) if k%2 else SIGN
            self.orient.append(sig[:,None]*sig)
        self.orient=np.array(self.orient)
        self.allowed=index[GA[:,None],GA]
        budget=np.zeros((len(MODES),T+1),np.int64)
        for d in range(1,24,2):
            mass=boundary_cells(48,2*d).reshape(24,2,24,2).sum((1,3))*(24-d)
            for k in range(len(MODES)):
                np.add.at(budget[k],self.allowed,C[k,d]*self.orient[k]*mass)
        b=budget[:,:T]/(2.*48**2*L*sv)
        self.gain=np.r_[coeff,np.stack([b,-b],axis=1).ravel()]
        self.lib=[]
        for dim in (24,12):
            name='mixed' if dim==24 else 'mixed12'
            lib=ctypes.CDLL(str(D/('mixed24.dylib' if dim==24 else 'mixed12.dylib')))
            fun=getattr(lib,name);p=ctypes.c_void_p
            fun.argtypes=[p,p,p,ctypes.c_int,ctypes.c_int,p,p,p,ctypes.c_int]
            self.lib.append(fun)
    def tables(self,x):
        physical=self.frozen/P+np.r_[0,x[:self.n]][self.slot]
        cones=unpack(x[self.n:].reshape(len(MODES),2,T))
        diff=(cones[:,0]-cones[:,1])[:,GA[:,None],GA]*self.orient
        total=(cones[:,0]+cones[:,1])[:,GA[:,None],GA]*self.orient
        mixed=np.einsum('kd,kab->dab',C[:,1::2]/L,diff,optimize=True)
        physical[1::2]+=mixed.repeat(2,1).repeat(2,2)
        real=np.einsum('kd,kab->dab',Q/L,total,optimize=True)
        return [(np.ascontiguousarray(physical),np.zeros_like(physical)),
                (np.ascontiguousarray(physical[::2,::2,::2]),np.ascontiguousarray(real))]
    def initial(self):
        x=np.zeros(len(self.gain))
        basis=C[:,1::2].T/L
        for a,b in zip(A,B):
            u,v=8+4*a,8+4*b
            plus=self.old[1::2,u,v]/P;minus=self.old[1::2,u,47-v]/P
            # Simultaneous fitting of same-sign and opposite-sign cells.
            coeff=np.linalg.lstsq(np.vstack((basis,basis*np.where(MODES%2,1,-1))),np.r_[plus,minus],rcond=None)[0]
            if a==b==0:matrix=np.zeros((len(MODES),S,S))
            matrix[:,a,b]=matrix[:,b,a]=coeff
        es,ev=np.linalg.eigh(matrix)
        for h,sign in enumerate((1,-1)):
            m=(ev*np.maximum(sign*es,0)[:,None,:])@ev.transpose(0,2,1)
            x[self.n:].reshape(len(MODES),2,T)[:,h]=m[:,A,B]*sv
        return x
    def scan(self,type_,tab,r,sweeps,grad=False):
        w=np.ascontiguousarray(tab[0],np.float32);k=np.ascontiguousarray(tab[1],np.float32)
        rows=np.ascontiguousarray(r,np.uint8);val=np.empty(len(r),np.float32)
        shape=(len(r),len(self.idx[type_][0])) if grad else 1
        im=np.empty(shape,np.float32);re=np.empty(shape,np.float32)
        self.lib[type_](w.ctypes.data,k.ctypes.data,rows.ctypes.data,len(r),sweeps,val.ctypes.data,im.ctypes.data,re.ctypes.data,int(grad))
        return (type_+1)*val,im,re
    def cuts(self,t,r,im,re):
        ii,jj=self.idx[t];m=len(r);jidx=np.arange(m)[:,None]
        a=np.zeros((m,self.n+1))
        np.add.at(a,(jidx,self.slots[t][jj-ii,r[:,ii],r[:,jj]]),im)
        raw=(self.base[t][jj-ii,r[:,ii],r[:,jj]]*im).sum(1)/P
        ys=r if t else r//2
        sl=self.allowed[ys[:,ii],ys[:,jj]]
        diag_slot=index[GA[ys],GA[ys]]
        dirsign=SIGN[ys[:,ii]]*SIGN[ys[:,jj]]
        co=np.zeros((m,len(MODES),2,T))
        for k in range(len(MODES)):
            v=np.zeros((m,T+1))
            if t:
                coeff=re*(Q[k,jj-ii]/L)
                np.add.at(v,(jidx,diag_slot),Q[k,0]/(2.*L))
            else:coeff=im*np.where((jj-ii)%2,C[k,jj-ii]/L,0.)
            if MODES[k]%2==0:coeff*=dirsign
            np.add.at(v,(jidx,sl),coeff)
            co[:,k,0]=v[:,:T]/sv
            co[:,k,1]=(1 if t else -1)*co[:,k,0]
        return (t+1)*np.c_[a[:,1:],co.reshape(m,-1)],(t+1)*raw
def precise(tab,r,sm=.002):
    w,real=tab;n=len(r);i,j=np.triu_indices(n,1)
    mat=np.zeros((n,n),complex);mat[i,j]=real[j-i,r[i],r[j]]-1j*w[j-i,r[i],r[j]]
    mat[j,i]=mat[i,j].conj();mat[np.diag_indices(n)]=real[0,r,r]
    init=np.sum(abs(mat),axis=1)
    for attempt in range(3):
        d=tighten_diagonal(mat,init,sm=sm)
        z=cho_solve((cholesky(np.diag(d)-mat,lower=True),True),np.eye(n))
        v=1/np.sqrt(z.diagonal().real);z*=v[:,None]*v
        lo=(mat*z.T).sum().real
        if d.sum()-lo<max(.08,2*n*sm):break
        if attempt==0:
            seed=parent.base.seeds(1,n,False,None)
            vec=parent.base.phase_iteration(mat[None],seed,40)[0]
            init=(vec.conj()*(mat@vec)).sum(1).real
        else:init=d+5
    return d,-z[i,j].imag,z[i,j].real
def search():
    m=Model();pools=pool_pair();rng=np.random.default_rng(68201)
    n=len(m.gain);base_act=float(action(m.frozen));cap=9790.;state=FOLDER/'master.npz'
    if state.exists():
        z=np.load(state);a,rhs,x,center,step=(z[k] for k in ('a','rhs','x','center','step'))
        step=int(step);best=float(z['best'])
    else:
        x=m.initial();center=x.copy();best=0.;step=0;a=np.zeros((0,n));rhs=np.empty(0)
    print('variables and coverage',n,[len(p) for p in pools],flush=True)
    active=[np.arange(24),np.arange(12)]
    pinned=[set(range(24)),set()]
    finish=1796045240
    while time.time()<finish:
        tabs=m.tables(x);high=0;full=step%15==0
        for t,(tab,pool) in enumerate(zip(tabs,pools)):
            ids=np.arange(len(pool)) if full else np.unique(np.r_[active[t],rng.choice(len(pool),8500,replace=False),
                                                         rng.integers(0,min(len(pool),65000),1200)])
            vals=m.scan(t,tab,pool[ids],8 if full else 15)[0]
            hot=ids[np.argsort(vals)[-340:]]
            vs,im,re=m.scan(t,tab,pool[hot],85,True)
            top=np.argsort(vs)[-60:];active[t]=hot
            hard=FOLDER/f'difficult{t}.npy'
            if hard.exists():pinned[t].update(map(int,np.load(hard)))
            pp=pool[hot[top]];im=im[top];re=re[top]
            exact=list(sorted(pinned[t]))
            if len(exact)>100:exact=rng.choice(exact,100,replace=False).tolist()
            truths=[]
            if exact:
                zz=[precise(tab,pool[idx]) for idx in exact]
                truths=[(t+1)*d.sum()/2 for d,_,_ in zz]
                pp=np.vstack([pp,pool[exact]])
                im=np.vstack([im,[e[1] for e in zz]]);re=np.vstack([re,[e[2] for e in zz]])
            feat,raw=m.cuts(t,pp,im,re)
            assert np.max(abs((raw+feat@x)[:len(top)]-vs[top]))<.1
            high=max(high,float(vs.max()),max(truths,default=0))
            a=np.vstack([a,feat]);rhs=np.r_[rhs,cap-raw-.25]
        score=(base_act+m.gain@x)*pi*pi/max(9789.,high)
        if full:
            print('scan',step,'estimate',score,'maximum',high,flush=True)
            if score>best or step%60==0:
                np.savez_compressed(FOLDER/f'scan-{step:05}.npz',x=x,high=high,estimate=score)
                if score>best:best=score;center=x.copy()
        if step%5==0:
            tmp=FOLDER/'stage.npz';np.savez_compressed(tmp,a=a,rhs=rhs,x=x,center=center,step=step,best=best);tmp.replace(state)
        boxes=np.r_[np.full(m.n,min(1600.,200+step*3)),np.full(n-m.n,min(1200.,300+step*2))]
        rho=max(.000012,.00035/(1+step/40))
        # A slack maintains feasibility even while learning the full core.
        mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(a),-np.ones((len(rhs),1))]),
            sparse.eye(n+1),-sparse.eye(n+1),sparse.hstack([-sparse.eye(n,format='csr')[m.n:],np.zeros((n-m.n,1))])],format='csc')
        cones=[clarabel.NonnegativeConeT(len(rhs)+2*(n+1))]+[clarabel.PSDTriangleConeT(S) for _ in range(2*len(MODES))]
        settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1;settings.max_iter=70
        sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(n,rho),1.e-7],format='csc'),
            np.r_[-m.gain-rho*center,.635],mat,np.r_[rhs,boxes,6000.,boxes,0.,np.zeros(n-m.n)],cones,settings).solve()
        if sol.x is None or not np.isfinite(sol.x).all():raise ValueError(sol.status)
        x=.65*x+.35*np.asarray(sol.x[:-1])
        if len(rhs)>1900:
            keep=np.argsort(rhs-a@x)[:850];a=a[keep];rhs=rhs[keep]
        step+=1
if __name__=='__main__':search()

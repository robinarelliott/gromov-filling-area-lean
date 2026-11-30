"""Jointly fit the coarsest interior band and the finer endpoint bands.
The inherited 12-anchor Fourier estimate covers all deeper profiles.
"""
from baseline import weights, parent
from doubling import put, action
from pathlib import Path
from fractions import Fraction
from math import pi
import numpy as np
import ctypes, time, sys
from scipy import sparse
import clarabel
N=24
P=parent.P
D=Path(__file__).parent
FOLDER=D/'fixed24'
FOLDER.mkdir(exist_ok=True)
grid=parent.grid
def design():
    slot=np.zeros((N,48,48),np.int32)
    ids={}
    c=[0]
    for d in range(1,24):
        area=grid.boundary_cells(48,2*d)
        # Include every attainable cell, including cells with zero boundary payoff
        # that share a coarser weight with an active cell.
        for a in range(48):
            for b in range(48):
                depth=min(a,b,47-a,47-b)
                if depth>=12:continue
                divisor=(1 if depth<=2 or (depth==3 and min(d,24-d)<=4) else
                         2 if depth<8 else 4)
                key=(divisor,*grid.orbit(48//divisor,d,a//divisor,b//divisor))
                if key not in ids:
                    ids[key]=len(c)
                    c.append(0)
                slot[d,a,b]=ids[key]
                c[ids[key]]+=(24-d)*int(area[a,b])
    # Zero entire unused classes. Coarsened cells crossing the boundary retain
    # their index on both sides of that boundary.
    renum=np.zeros(len(c),np.int32)
    live=np.flatnonzero(c)
    renum[live]=np.arange(1,len(live)+1)
    return renum[slot],np.array(c)[live]/(2.*48**2)
def cases():
    filename=FOLDER/'profiles.npy'
    if filename.exists():return np.load(filename)
    s,n=parent.extra_slots(48,3,4)
    # Injective identifiers for all short-range half-grid entries. Every
    # unrecorded fine choice is irrelevant once its unit parent is fixed.
    rr=[grid.representatives(2,k) for k in (0,1,2)]
    rr.append(parent.inherited.transition_profiles(s))
    rr.append(2*grid.representatives(1,2))
    rr.append(2*parent.shell_three())
    rr.append(4*parent.inherited.interior_profiles())
    print('covered bands',list(map(len,rr)),flush=True)
    result=np.ascontiguousarray(np.vstack(rr),np.uint8)
    np.save(filename,result)
    return result
def get_kernel():
    lib=ctypes.CDLL(str(D/'phase24.dylib'))
    c=ctypes.c_int;p=ctypes.c_void_p
    lib.scan.argtypes=[p,p,c,c,p,p,c]
    def scan(table,rows,sweeps,grad=False):
        t=np.ascontiguousarray(table,np.float32)
        r=np.ascontiguousarray(rows,np.uint8)
        out=np.empty(len(rows),np.float32)
        g=np.empty((len(rows),276) if grad else 1,np.float32)
        lib.scan(t.ctypes.data,r.ctypes.data,len(r),sweeps,out.ctypes.data,g.ctypes.data,int(grad))
        return out,g
    return scan
def run():
    rng=np.random.default_rng(11921)
    slot,c=design()
    frozen=weights()
    pool=cases()
    scan=get_kernel()
    n=len(c); limit=parent.BUDGET
    i,j=np.triu_indices(24,1)
    def tab(x):return frozen+np.r_[0,np.rint(P*x).astype(np.int64)][slot]
    def add(x,rows,it):
        val,det=scan(tab(x)/P,rows,it,True)
        features=np.zeros((len(rows),n+1))
        sl=slot[j-i,rows[:,i],rows[:,j]]
        np.add.at(features,(np.arange(len(rows))[:,None],sl),det)
        # Use independently evaluated unperturbed entries, avoiding accumulation
        # of loss from the fast scan's float32 objective.
        orig=(frozen[j-i,rows[:,i],rows[:,j]]*det).sum(1)/P
        return features[:,1:],limit-orig-.4,val
    known=FOLDER/'master.npz'
    if known.exists():
        z=np.load(known);A,rhs,x,center,active,step=(z[k] for k in ('A','rhs','x','center','active','step')); step=int(step)
    else:
        center=np.zeros(n);x=center.copy()
        A=np.zeros((0,n));rhs=np.empty(0);step=0
        active=np.unique(np.r_[np.arange(100),rng.choice(len(pool),450,replace=False)])
    from doubling import matrix,proposal
    pinned=set(range(24))
    base_act=float(action(frozen))
    best=6.069903501007728
    deadline=1796045240
    while time.time()<deadline:
        # Screen all shells every few master iterations. On other steps, draw
        # separately from each depth so the narrowest strata continue to compete.
        full=step%18==0
        if full:
            scope=np.arange(len(pool))
        else:
            scope=np.unique(np.r_[active,rng.choice(len(pool),6500,replace=False),
                                rng.integers(0,50000,1100),rng.integers(50000,120000,900)])
        val,_=scan(tab(x)/P,pool[scope],7 if full else 16)
        hot=scope[np.argsort(val)[-min(600,len(scope)):]]
        new,rr,high=add(x,pool[hot],95)
        keep=np.argsort(high)[-110:]
        A=np.vstack([A,new[keep]]);rhs=np.r_[rhs,rr[keep]]
        if (FOLDER/'difficult.npy').exists():
            pinned.update(map(int,np.load(FOLDER/'difficult.npy')))
        if len(pinned)>300:
            sub=rng.choice(sorted(pinned),300,replace=False)
        else:sub=sorted(pinned)
        exact_high=0.
        for k in sub:
            row=pool[k]
            if k==sub[0]:tab_now=tab(x)
            d,g=proposal(matrix(tab_now,row),.002)
            exact_high=max(exact_high,d.sum()/2)
            det=g[i,j]
            inner=np.bincount(slot[j-i,row[i],row[j]],det,minlength=n+1)[1:]
            A=np.vstack([A,inner])
            rhs=np.r_[rhs,limit-(frozen[j-i,row[i],row[j]]*det).sum()/P-.4]
        active=np.unique(np.r_[hot,list(pinned),rng.choice(active,min(len(active),500),replace=False)])
        scale=max(limit,float(high.max()),exact_high)
        benefit=(base_act+c@x)*pi*pi/scale
        if full:
            print('global scan',step,len(scope),float(high.max()),benefit,flush=True)
            if benefit>best or step%90==0:
                best=max(benefit,best)
                np.savez_compressed(FOLDER/f'scan-{step:05}.npz',x=x,table=tab(x),ratio_est=benefit,high=high.max(),hot=hot)
                if benefit>=best:center=x.copy()
        if step%5==0:
            pending=FOLDER/'master.partial.npz'
            np.savez_compressed(pending,A=A,rhs=rhs,x=x,center=center,active=active,step=step)
            pending.replace(known)
        rho=max(.000008,.00015/(1+step/18))
        mat=sparse.hstack([sparse.csr_matrix(A),-np.ones((len(rhs),1))])
        mat=sparse.vstack([mat,sparse.eye(n+1),-sparse.eye(n+1)],format='csc')
        bounds=np.full(n,min(500.,70.+step))
        settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1
        sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(n,rho),1.e-7],format='csc'),
            np.r_[-c-rho*center,base_act/limit],mat,np.r_[rhs,bounds,300.,bounds,0.],
            [clarabel.NonnegativeConeT(mat.shape[0])],settings).solve()
        if 'Solved' not in str(sol.status):raise ValueError(sol.status)
        x=.65*x+.35*np.array(sol.x[:-1])
        if len(rhs)>1900:
            keep=np.argsort(rhs-A@x)[:950]
            A=A[keep];rhs=rhs[keep]
        step+=1
if __name__=='__main__':run()

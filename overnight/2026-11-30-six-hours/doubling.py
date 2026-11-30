"""Search and replay an outer-band extension of a verified antipodal coarea table."""
from baseline import parent, weights
from pathlib import Path
from fractions import Fraction
from itertools import combinations
from math import pi
import argparse, json, time
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import cho_solve, cholesky
from VerifyTwentyFourPair6017 import orbit, tighten_diagonal
from VerifyTwentyFourPairTwoGrid import boundary_cells
from VerifyTwentyFourPairCompactBound import schur_check
P=parent.P
def put(path, data):
    import os
    sibling=path.with_name(path.name+'.'+str(os.getpid())+'.partial')
    sibling.write_text(json.dumps(data))
    sibling.replace(path)
def extend(n, old):
    # Preserve the two disjoint parity blocks and the physical distance bins.
    bins=old.shape[1]
    assert n==2*old.shape[0] and n%bins==0
    result=np.zeros((n,n,n),np.int64)
    result[::2]=old.repeat(n//bins,1).repeat(n//bins,2)
    return result
def rows(n, depth):
    # Antiperiodic word starts at its global minimum k, ends at n-1-k.
    # Each step is 1 minus 0, 1 or 2. All deficits sum to 2k+1.
    for k in range(depth+1):
        deficit=2*k+1
        def enumerate_steps(i,y,remaining,path):
            if i==n:
                if remaining==0:yield path
                return
            for loss in range(max(0,remaining-2*(n-i-1)), min(2,remaining)+1):
                v=y+1-loss
                if k<=v<n-k:
                    yield from enumerate_steps(i+1,v,remaining-loss,path+[y])
        for word in enumerate_steps(0,k,deficit,[]):
            # Signed rotations and reversals preserve the absolute norm.
            ext=word+[n-1-a for a in word]
            if any([ext[(j+sg*i)%(2*n)] for i in range(n)] < word
                   for j,x in enumerate(ext) if x==k for sg in (-1,1)):continue
            yield word
def design(n,depth):
    lookup={}
    slot=np.zeros((n,n,n),np.int32)
    sums=[0]
    for d in range(1,n):
        area=boundary_cells(n,d)
        for a,b in zip(*np.nonzero(area)):
            if min(a,b,n-1-a,n-1-b)>depth:continue
            key=tuple(map(int,orbit(n,d,a,b)))
            if key not in lookup:
                lookup[key]=len(sums)
                sums.append(0)
            idx=lookup[key]
            slot[d,a,b]=idx
            sums[idx]+=(n-d)*int(area[a,b])
    return slot,np.asarray(sums[1:])/(2.*n*n)
def action(table):
    n=len(table)
    bins=table.shape[1]
    return Fraction(sum((n-d)*int(np.sum(table[d]*boundary_cells(bins,bins*d//n))) for d in range(1,n)),2*bins*bins*P)
def matrix(table,r):
    n=len(r)
    i,j=np.triu_indices(n,1)
    w=np.zeros((n,n),np.int64)
    w[i,j]=table[j-i,r[i],r[j]]
    return w-w.T
def proposal(w,sm=.02):
    n=len(w)
    h=(-1j/P)*w
    d=tighten_diagonal(h,np.sum(abs(h),axis=1),sm=sm)
    for attempt in range(3):
        k=np.diag(d)-h
        chol=cholesky(k,lower=True,check_finite=False)
        z=cho_solve((chol,True),np.eye(n),check_finite=False)
        norm=1/np.sqrt(z.diagonal().real)
        z*=norm[:,None]*norm
        gap=.5*(d.sum()-(h*z.T).sum().real)
        if gap<max(.06,n*sm*1.4):break
        init=quick_diag(w,35) if attempt==0 else d+5.
        d=tighten_diagonal(h,init,sm=min(.002,sm))
    return d,-z.imag
def quick_diag(w,cycles=55):
    n=len(w)
    h=-1j*w/P
    v=np.exp(1j*pi*np.arange(n)[:,None]*np.array([1,3,5])[None,:]/n)/np.sqrt(3)
    # Cyclic coordinate ascent updates the local field after each change.
    field=h@v
    for sweep in range(cycles):
        for i in (range(n) if sweep%2==0 else reversed(range(n))):
            new=field[i]/max(np.linalg.norm(field[i]),1e-20)
            field+=h[:,i,None]*(new-v[i])
            v[i]=new
    d=np.maximum(0,(field*v.conj()).sum(axis=1).real)
    d+=max(0.,-np.linalg.eigvalsh(np.diag(d)-h)[0])+.002
    return d
def integer_witness(w,d,budget):
    n=len(w)
    diag=np.ceil(d*P).astype(np.int64)
    extra=(2*P*budget-int(diag.sum()))//n
    if extra<0:return False
    diag+=int(extra)
    # Rounding every Schur complement down in Hermitian matrix order.
    if schur_check(np.zeros((1,n,n),np.int64),-w[None],diag[None])[0]:return True
    # Compute an integer complex Gram factor. Cauchy-Schwarz bounds every
    # product sum by the largest squared row norm of the rounded factor.
    scale=32768
    h=np.diag(diag)+1j*w
    pad=np.linalg.eigvalsh(h)[0]*.65
    if pad<=0:return False
    try:l=np.linalg.cholesky(h-pad*np.eye(n))*scale
    except np.linalg.LinAlgError:return False
    a=np.rint(l.real).astype(np.int64); b=np.rint(l.imag).astype(np.int64)
    m=max(int(abs(a).max()),int(abs(b).max()))
    assert 2*n*m*m < 2**63
    assert int((a*a+b*b).sum(1).max()) < 2**60
    assert max(int(np.abs(w).max()),int(abs(diag).max()))*scale**2<2**60
    real=scale**2*np.diag(diag)-a@a.T-b@b.T
    imag=scale**2*w-b@a.T+a@b.T
    assert n*(int(abs(real).max())+int(abs(imag).max()))<2**63
    return bool(np.all(real.diagonal() >= (abs(real)+abs(imag)).sum(1)-abs(real.diagonal())))
def certify(table,allrows,budget):
    ids=np.arange(len(allrows))
    if len(table)==48 and len(ids)>100:
        import ctypes
        lib=ctypes.CDLL(str(Path(__file__).parent/'verify48.dylib'))
        ptr=ctypes.c_void_p
        lib.verify48.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int64,ptr]
        r8=np.ascontiguousarray(allrows,np.uint8);out=np.empty(len(ids),np.uint8)
        assert table.dtype==np.int64 and table.flags.c_contiguous and abs(table).max()<2**25
        lib.verify48(table.ctypes.data,r8.ctypes.data,len(ids),16,int(2*P*budget),out.ctypes.data)
        ids=ids[out==0]
    for j in ids:
        r=allrows[j]
        w=matrix(table,r)
        d=quick_diag(w,12)
        if integer_witness(w,d,budget):continue
        d,_=proposal(w,.001)
        if not integer_witness(w,d,budget):return False,j
    return True,len(allrows)
def load_parent(source,n):
    if source is None:
        assert n==48
        return weights(),Fraction(parent.BUDGET)
    proof=json.loads(source.read_text())
    assert proof['n']*2==n
    table,budget=load_parent(Path(proof['parent']) if proof['parent'] else None,n//2)
    tab=extend(n//2,table)
    sl,_=design(n//2,proof['depth'])
    return tab+np.r_[0,proof['delta']][sl],Fraction(proof['budget'])
def run(opts):
    n=opts.n
    destination=opts.output
    destination.mkdir(parents=True,exist_ok=True)
    base,old_budget=load_parent(opts.parent,n)
    frozen=extend(n,base)
    assert action(frozen)==2*action(base)
    floor=2*old_budget
    slot,coeff=design(n,opts.depth)
    allrows=np.array(list(rows(n,opts.depth)),np.int16)
    rng=np.random.default_rng(opts.seed)
    idx=np.arange(len(allrows))
    i,j=np.triu_indices(n,1)
    width=len(coeff)
    path=destination/'verified.json'
    print('n, rows, weights, inherited',n,len(idx),width,float(action(frozen)/floor)*pi*pi,flush=True)
    if opts.verify:
        p=json.loads(path.read_text())
        assert (p['n'],p['depth'],p['parent'])==(n,opts.depth,str(opts.parent) if opts.parent else None)
        tab=frozen+np.r_[0,p['delta']][slot]
        b=Fraction(p['budget'])
        assert b>=floor and str(action(tab)/b)==p['ratio'] and certify(tab,allrows,b)[0]
        print('Exact replay passed',p['ratio'],p['area'],flush=True)
        return
    best=float(action(frozen)/floor)*pi*pi
    if path.exists():
        p=json.loads(path.read_text())
        best=p['area']
        center=np.array(p['delta'])/P
    else:center=np.zeros(width)
    x=center.copy()
    A=[];rhs=[]
    active=idx if len(idx)<=50 else np.unique(np.r_[np.arange(24),rng.choice(idx,45,replace=False)])
    pinned=set(range(min(len(idx),24)))
    record=best
    for step in range(10000):
        if time.time()>=opts.until:return
        table=frozen+np.r_[0,np.rint(P*x).astype(np.int64)][slot]
        vals=[]
        batch=active if len(idx)<=50 else np.unique(np.r_[active,rng.choice(idx,30,replace=False)])
        for k in batch:
            r=allrows[k]
            w=matrix(table,r)
            d,g=proposal(w)
            # trace((-i W)Z)/2 = sum W_ij Im Z_ij for the chosen sign convention below.
            # proposal returns minus the imaginary part of Z on the upper triangle.
            v=np.sum(w[i,j]*g[i,j])/P
            assert np.isfinite(v) and v <= d.sum()/2 + .001, (v,d.sum()/2)
            feats=np.bincount(slot[j-i,r[i],r[j]],g[i,j],minlength=width+1)[1:]
            base_value=np.sum(frozen[j-i,r[i],r[j]]*g[i,j])/P
            A.append(feats)
            rhs.append(float(floor)-base_value-.5)
            vals.append(d.sum()/2)
        high=max(vals)
        if len(idx)>50 and step%7==0:
            import ctypes
            lib=ctypes.CDLL(str(Path(__file__).parent/'verify48.dylib'))
            ptr=ctypes.c_void_p
            lib.verify48.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int64,ptr]
            r8=np.ascontiguousarray(allrows,np.uint8)
            out=np.empty(len(idx),np.uint8)
            test=max(floor,Fraction(int(np.ceil(high+.18))))
            lib.verify48(table.ctypes.data,r8.ctypes.data,len(idx),15,int(2*P*test),out.ctypes.data)
            failed=np.flatnonzero(out==0)
            if len(failed)>45:failed=rng.choice(failed,45,replace=False)
            for kk in failed:
                r=allrows[kk];w=matrix(table,r);d,g=proposal(w,.003)
                if d.sum()/2>float(floor)-3:pinned.add(int(kk))
                high=max(high,d.sum()/2)
                feats=np.bincount(slot[j-i,r[i],r[j]],g[i,j],minlength=width+1)[1:]
                orig=np.sum(frozen[j-i,r[i],r[j]]*g[i,j])/P
                A.append(feats);rhs.append(float(floor)-orig-.5)
        # Permit a higher norm if the gained action pays for it.
        budget=max(floor,Fraction(int(np.ceil(8*(high+.18))),8))
        candidate=float(action(table)/budget)*pi*pi
        if step%5==0:print('step',step,'estimate',round(candidate,8),'norm',round(high,3),'best',best,flush=True)
        if np.any(x) and candidate>best+.00002 and (len(idx)<=50 or step%10==0):
            ok,k=certify(table,allrows,budget)
            if ok:
                ratio=action(table)/budget
                best=float(ratio)*pi*pi
                put(path,dict(n=n,depth=opts.depth,parent=str(opts.parent) if opts.parent else None,
                        delta=np.rint(P*x).astype(int).tolist(),budget=str(budget),ratio=str(ratio),area=best,profiles=len(idx)))
                center=x.copy()
                print('Verified',best,flush=True)
            else:pinned.add(int(k))
        active=np.unique(np.r_[list(sorted(pinned)),batch[np.argsort(vals)[-20:]]]).astype(int)
        trust=min(opts.trust,50*1.06**min(step,100))
        # A proximal quadratic keeps the cutting-plane master well conditioned.
        import clarabel
        from scipy import sparse
        m=len(rhs)
        rho=max(.000001,.0001/(1+step/10))
        mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(A),-np.ones((m,1))]),sparse.eye(width+1),-sparse.eye(width+1)],format='csc')
        limit=np.r_[np.full(width,trust),600.]
        lower=np.r_[np.full(width,trust),0.]
        settings=clarabel.DefaultSettings()
        settings.verbose=False
        settings.max_threads=1
        sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(width,rho),1.e-7],format='csc'),
              np.r_[-coeff-rho*center,float(action(frozen)/floor)],mat,np.r_[rhs,limit,lower],
              [clarabel.NonnegativeConeT(mat.shape[0])],settings).solve()
        if not np.isfinite(sol.x).all():raise ValueError(sol.status)
        x=.8*x+.2*np.asarray(sol.x)[:-1]
        if len(A)>3000:
            # Retain the most binding old constraints.
            keep=np.argsort(np.array(rhs)-np.asarray(A)@x)[:1500]
            A=[A[k] for k in keep];rhs=[rhs[k] for k in keep]
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--n',type=int,default=48)
    ap.add_argument('--depth',type=int,default=0)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--parent',type=Path)
    ap.add_argument('--until',type=float,default=float('inf'))
    ap.add_argument('--trust',type=float,default=600.)
    ap.add_argument('--seed',type=int,default=483)
    ap.add_argument('--verify',action='store_true')
    run(ap.parse_args())

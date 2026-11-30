"""Checkpointed numerical search for a fixed 24-pair filling-area certificate.

Only the zero search vector has the inherited proof from VerifyTwentyFourPairInterior.
Each nonzero candidate needs an independent exhaustive norm certificate.
"""
import os

for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
import signal
import sys
import tempfile
import time

import numpy as np
from scipy import sparse

try:
    import clarabel
except ImportError:
    # Also support the already installed uv copy on the research workstation.
    candidates = sorted((Path.home()/".cache/uv/archive-v0").glob(
        "*/lib/python3.11/site-packages/clarabel/__init__.py"))
    if not candidates:
        raise SystemExit("Install clarabel in the Python environment before running.")
    sys.path.append(str(candidates[-1].parents[1]))
    import clarabel

import VerifyTwentyFourPairInterior as inherited
from ArchiveTwentyFourPairCandidates import ROW, archive, norm_floor

grid = inherited.grid
base = inherited.base
P = inherited.P
U = float(inherited.BUDGET)
I, J = np.triu_indices(24, 1)
VERSION = 1
STOP = False


def atomic_npz(path, *, keep_candidate=False, **fields):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="."+path.name,
                                     suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
        try:
            np.savez_compressed(f, **fields)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            if keep_candidate:
                archive(temp.read_bytes(),path.parent/'archive')
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def new_slots(q, active):
    n = 24*q
    table = np.zeros((24,n,n), dtype=np.int16)
    classes = {}
    for d in range(1,24):
        for a,b in zip(*np.nonzero(grid.boundary_cells(n,q*d))):
            if active(d,min(a,b,n-1-a,n-1-b)):
                key = grid.orbit(n,d,a,b)
                if key not in classes:
                    classes[key] = len(classes)+1
                table[d,a,b] = classes[key]
    return table, len(classes)


class Model:
    def __init__(self, family):
        _, _, unit, half, _ = inherited.weight_tables()
        u, uv = grid.parameter_table(1,1,grid.UNIT)
        h, hv = grid.parameter_table(2,0,grid.HALF)
        if family == "joint":
            near, nn = new_slots(2,lambda d,m: 3 <= m <= 9)
            active_half = 9
        else:
            near, nn = new_slots(2,lambda d,m: m == 3 and min(d,24-d) <= 4)
            active_half = 3
        fine, fn = new_slots(1,lambda d,m: m == 3 if family=="depth3" else m >= 3)
        def shift(a, off):
            return np.where(a,a+off,0).astype(np.int16)
        uh = len(uv)+len(hv)-2
        self.n = uh+nn+fn
        self.slot = {1: [u,shift(fine,uh+nn)]}
        self.slot[2] = [a.repeat(2,1).repeat(2,2) for a in self.slot[1]]
        self.slot[2] += [shift(h,len(uv)-1),shift(near,uh)]
        self.orig = {1: unit, 2: half}
        self.family = family
        self.strata = ([(2,d) for d in range(active_half+1)] +
                       [(1,d) for d in range((active_half+1)//2,
                                              4 if family=="depth3" else 12)])
        coeff = np.zeros(self.n+1,dtype=np.int64)
        for d in range(1,24):
            m = (24-d)*grid.boundary_cells(48,2*d)
            for slot in self.slot[2]:
                np.add.at(coeff,slot[d].ravel(),m.ravel())
        self.actions = coeff[1:]/(2*48**2)

    def physical(self,w):
        W = np.r_[0,np.rint(P*w).astype(np.int64)]
        return {q: self.orig[q]+sum(W[s] for s in self.slot[q]) for q in (1,2)}

    @staticmethod
    def action(half):
        total = sum((24-d)*int((grid.boundary_cells(48,2*d)*half[d]).sum())
                    for d in range(1,24))
        return Fraction(total,2*48**2*P)

    def evaluate(self,w,rows,sweeps,gradient=False):
        scores = np.zeros(len(rows))
        grad = np.zeros((len(rows),self.n+1)) if gradient else None
        W = np.r_[0,w]
        for q in (1,2):
            ids = np.flatnonzero(rows[:,0]==q)
            for start in range(0,len(ids),180):
                t=ids[start:start+180]
                r=rows[t,1:]
                key=J-I, r[:,I], r[:,J]
                bins=[slot[key] for slot in self.slot[q]]
                weights=self.orig[q][key]/P
                for v in bins:
                    weights += W[v]
                matrix=np.zeros((len(t),24,24),complex)
                matrix[:,I,J],matrix[:,J,I]=-1j*weights,1j*weights
                z=base.phase_iteration(matrix,base.seeds(len(t),24,False,None),sweeps)
                scores[t]=.5*(z.conj()*(matrix@z)).sum((1,2)).real
                if gradient:
                    det=(z[:,I].conj()*z[:,J]).sum(2).imag
                    for v in bins:
                        np.add.at(grad,(t[:,None],v),det)
        return (scores,grad[:,1:]) if gradient else scores


@lru_cache(maxsize=900)
def sampler(q,depth,steps,beta):
    low,high=depth,24*q-1-depth
    limit=q*(24//steps)
    @lru_cache(None)
    def kernel(j,y):
        if j==steps:
            return (),None,float(y==high)
        nxt=[k for k in range(max(low,y-limit),min(high,y+limit)+1)
             if abs(k-high)<=limit*(steps-j-1)]
        costs=np.array([kernel(j+1,k)[2]*np.exp(-beta*(k!=y)) for k in nxt])
        return np.asarray(nxt),costs/costs.sum(),costs.sum()
    return kernel


def draws(q,depth,steps,beta,n,rng):
    kernel=sampler(q,depth,steps,beta)
    a=np.full((n,steps),depth,np.int8)
    for j in range(1,steps):
        for y in np.unique(a[:,j-1]):
            ix=np.flatnonzero(a[:,j-1]==y)
            nxt,p,_=kernel(j-1,int(y))
            a[ix,j]=rng.choice(nxt,len(ix),p=p)
    return a


def midpoint_adversaries(table,q,depth,rng,howmany=2):
    # For a fixed even half-profile, all odd labels are independent intervals.
    # Evaluate both parity blocks with angular modes and optimize their relative phase.
    a0,b0=np.triu_indices(12,1)
    i,j=np.indices((12,12))
    gap=2*j+1-2*i
    output=[]
    for _ in range(howmany):
        beta=float(rng.choice([0.,1.,2.,4.,7.]))
        a=draws(q,depth,12,beta,1,rng)[0]
        end=24*q-1-depth
        nxt=np.r_[a[1:],end]
        left=np.maximum(depth,np.maximum(a,nxt)-q)
        right=np.minimum(end,np.minimum(a,nxt)+q)
        radix=(right-left+1).astype(np.int64)
        count=int(radix.prod())
        numbers=np.arange(count) if count<=2200 else rng.choice(count,2200,replace=False)
        odds=np.empty((len(numbers),12),np.int8)
        for t in range(12):
            odds[:,t]=left[t]+numbers%radix[t]
            numbers//=radix[t]
        crossed=np.zeros((12,12,24*q))
        for c in np.unique(odds):
            crossed[:,:,c]=np.where(gap>0,table[gap,a[i],c],
                                    -table[-gap,c,a[i]])/P
        even=table[2*(b0-a0),a[a0],a[b0]]/P
        odd=table[2*(b0-a0),odds[:,a0],odds[:,b0]]/P
        val=np.full(len(odds),-np.inf)
        for k in (1,3):
            x=even@np.sin(k*np.pi*(b0-a0)/12)
            for ell in (1,3):
                y=odd@np.sin(ell*np.pi*(b0-a0)/12)
                for sign in (1,-1):
                    z=np.exp(1j*np.pi*(sign*ell*j-k*i)/12)
                    cross=(crossed*z[:,:,None]).sum(0)
                    v=np.abs(cross[np.arange(12),odds].sum(1))
                    val=np.maximum(val,x+sign*y+v)
        best=np.argsort(val)[-10:]
        r=np.empty((len(best),24),np.int8)
        r[:,::2],r[:,1::2]=a,odds[best]
        output.append(r)
    return np.concatenate(output)


def add_rows(state,q,rows,protect=False):
    added=[]
    for row in np.unique(rows,axis=0):
        record=bytes([q])+row.astype(np.int8,copy=False).tobytes()
        if record not in state.lookup:
            idx=len(state.lookup)
            state.lookup[record]=idx
            added.append(np.frombuffer(record,dtype=np.int8))
        if protect:
            state.adversaries.add(state.lookup[record])
    if added:
        state.pool=np.vstack((state.pool,added))


class State:
    def __init__(self,m,seed):
        self.seed=seed
        self.rng=np.random.default_rng(seed)
        self.iteration=0
        self.cursor=0
        self.w=np.zeros(m.n)
        self.best=np.zeros(m.n)
        self.cuts=np.empty((0,m.n))
        self.rhs=np.empty(0)
        self.protected=np.empty(0,dtype=bool)
        self.pool=np.empty((0,25),np.int8)
        self.lookup={}
        self.adversaries=set()
        self.hot=np.empty(0,dtype=int)
        self.best_score=0.
        self.best_norm=U
        self.cycles=0

    def save(self,path,m):
        c=sparse.csr_matrix(self.cuts)
        atomic_npz(path,version=VERSION,seed=self.seed,family=m.family,
            iteration=self.iteration,cursor=self.cursor,cycles=self.cycles,
            rng=json.dumps(self.rng.bit_generator.state),w=self.w,best=self.best,
            data=c.data,indices=c.indices,indptr=c.indptr,rhs=self.rhs,
            protected=self.protected,pool=self.pool,hot=self.hot,
            adversaries=np.array(sorted(self.adversaries),dtype=int),
            best_score=self.best_score,best_norm=self.best_norm)

    def restore(self,path,m):
        with np.load(path,allow_pickle=False) as a:
            if (int(a["version"])!=VERSION or str(a["family"])!=m.family
                    or int(a["seed"])!=self.seed or len(a["w"])!=m.n):
                raise ValueError("Checkpoint version, seed or family mismatch")
            for key in ("iteration","cursor","cycles"):
                setattr(self,key,int(a[key]))
            for key in ("w","best","rhs","protected","pool","hot"):
                setattr(self,key,a[key])
            self.cuts=sparse.csr_matrix((a["data"],a["indices"],a["indptr"]),
                shape=(len(self.rhs),m.n)).toarray()
            self.lookup={r.tobytes():i for i,r in enumerate(self.pool)}
            self.adversaries=set(map(int,a["adversaries"]))
            self.rng.bit_generator.state=json.loads(str(a["rng"]))
            self.best_score=float(a["best_score"])
            self.best_norm=float(a["best_norm"])


def publish(m,state,path):
    physical=m.physical(state.best)
    action=m.action(physical[2])
    estimate=float(action)*np.pi**2/max(U,state.best_norm)
    atomic_npz(path,keep_candidate=True,parameters=np.rint(P*state.best).astype(np.int64),
               unit=physical[1],half=physical[2],action_numerator=action.numerator,
               action_denominator=action.denominator,sampled_norm_lower=state.best_norm,
               search_estimate=estimate,certified=bool(np.all(state.best==0)),
               family=m.family,seed=state.seed,iteration=state.iteration,
               profiles=len(state.pool))
    return estimate


def add_cut_batch(m,state,where,w,protect=False):
    if not len(where):
        return
    v,g=m.evaluate(w,state.pool[where],28,True)
    state.cuts=np.vstack((state.cuts,g))
    state.rhs=np.r_[state.rhs,U-v+g@w]
    protected=np.full(len(where),protect,dtype=bool)
    state.protected=np.r_[state.protected,protected]


def solve_master(m,state,seconds):
    n=m.n
    cuts=sparse.csr_matrix(state.cuts)
    A=sparse.vstack((sparse.hstack((cuts,-np.ones((len(state.rhs),1)))),
        sparse.csr_matrix(np.r_[np.zeros(n),-1.][None])),format="csc")
    rho=max(.00016,.012*(.963**min(160,state.iteration)))
    settings=clarabel.DefaultSettings()
    settings.verbose=False
    settings.max_iter=80
    settings.max_threads=1
    settings.time_limit=max(.05,min(60.,seconds))
    cost=sparse.diags(np.r_[np.full(n,rho),1e-7],format="csc")
    c=np.r_[-m.actions-rho*state.best,.625]
    sol=clarabel.DefaultSolver(cost,c,A,np.r_[state.rhs-.45,0.],
        [clarabel.NonnegativeConeT(len(state.rhs)+1)],settings).solve()
    if str(sol.status) not in ("Solved","AlmostSolved"):
        return
    x=np.asarray(sol.x)
    if not np.isfinite(x).all():
        return
    state.w=x[:-1]
    if len(state.rhs)>2350:
        slack=state.rhs-state.cuts@state.w+x[-1]
        # Persist the entire adversarial profile set even after its tangent
        # is replaced. Preserve up to 550 strongest explicit adversarial cuts.
        adv=np.flatnonzero(state.protected)
        adv=adv[np.argsort(slack[adv])[:550]]
        active=np.flatnonzero(np.asarray(sol.z[:-1])>1e-7)
        keep=np.unique(np.r_[adv,active,np.argsort(slack)[:800]])
        state.cuts=state.cuts[keep]
        state.rhs=state.rhs[keep]
        state.protected=state.protected[keep]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seconds",type=float,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--family",choices=("joint","unit","depth3"),default="joint")
    parser.add_argument("--resume",action="store_true",help="Require a prior checkpoint (automatic when present)")
    parser.add_argument("--initial",type=Path,help="Optional matching numerical candidate .npz")
    args=parser.parse_args()
    if args.seconds<=0:
        parser.error("--seconds must be positive")
    deadline=time.monotonic()+args.seconds
    def interrupted(*_):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    args.output.mkdir(parents=True,exist_ok=True)
    statefile=args.output/"checkpoint.npz"
    candidate=args.output/"candidate.npz"
    m=Model(args.family)
    st=State(m,args.seed)
    if statefile.exists():
        st.restore(statefile,m)
    elif args.resume:
        parser.error("--resume requires checkpoint.npz")
    elif args.initial:
        with np.load(args.initial,allow_pickle=False) as c:
            if c["parameters"].shape!=(m.n,):
                parser.error("Initial candidate has incompatible parameter dimension")
            st.w=c["parameters"].astype(float)/P

    # Profiles previously separating a high-action joint-grid fit. They are
    # feasible 24-step words and stay useful across seed changes.
    known = np.asarray([[2,3,4,5,5,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43],[2,4,5,4,4,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,37,39,41],[2,5,7,5,7,8,10,12,14,16,18,19,21,23,25,27,29,31,33,35,37,39,40,39,40],[2,6,7,6,8,9,10,12,14,16,18,20,21,23,25,26,28,30,32,34,33,34,36,38,39],[2,7,9,7,9,10,12,14,16,18,20,22,23,25,27,29,31,32,34,36,38,40,38,40,39],[2,8,10,10,12,14,16,18,19,21,23,25,27,29,31,33,34,35,37,39,37,39,38,39,38],[2,9,11,9,11,13,15,17,19,21,23,25,27,29,31,33,34,36,37,38,38,38,38,38,37],[1,5,6,5,5,5,6,5,6,5,6,7,8,9,10,10,11,12,13,14,15,16,17,18,18],[1,6,7,6,6,6,7,7,8,9,10,9,8,9,10,11,12,13,14,15,14,15,16,17,16],[1,7,8,7,8,7,7,7,7,7,8,8,9,8,9,10,10,11,12,13,13,14,13,14,15],[1,8,9,10,9,10,9,10,9,10,11,12,11,12,13,14,13,14,13,14,13,14,15,15,15],[1,9,10,9,10,9,9,9,9,10,9,10,9,10,9,10,11,12,11,12,11,12,12,12,13],[1,10,11,10,11,10,11,11,12,11,12,11,12,11,12,13,12,13,12,13,12,13,12,13,12],[1,11,12,11,12,11,12,11,12,12,11,12,11,12,11,12,11,12,11,12,11,12,11,12,11],[1,3,4,3,4,5,6,7,8,8,9,10,11,12,13,14,13,13,14,15,16,16,17,18,19],[1,4,5,6,7,6,7,8,9,10,11,12,13,14,13,14,15,16,15,16,17,18,18,18,18],[1,5,6,6,7,6,6,7,8,9,9,8,9,10,11,12,13,12,13,14,14,15,15,16,17],[1,6,6,6,7,6,7,6,7,8,9,10,11,10,9,10,11,12,13,14,15,16,15,16,16],[1,7,8,7,8,8,9,10,11,12,13,12,11,12,13,14,15,16,15,16,15,16,16,16,16],[1,8,8,9,10,11,12,11,10,10,9,10,11,11,12,12,13,14,14,13,12,11,12,13,14],[1,9,9,9,10,9,10,9,9,9,9,9,10,10,11,10,11,12,11,12,11,12,12,12,13],[1,10,10,10,11,10,11,12,12,13,12,11,11,10,11,12,13,13,13,13,12,12,11,12,13],[1,11,11,11,12,11,11,12,11,11,12,11,11,12,11,12,12,11,12,11,11,12,12,11,12]],dtype=np.int8)
    known = np.vstack((known, np.array((2,*ROW),dtype=np.int8)))
    for record in known:
        q = int(record[0]); r = record[1:]
        if (q,int(r[0])) in m.strata:
            assert np.all(np.abs(np.diff(np.r_[r,24*q-1-r[0]]))<=q)
            add_rows(st,q,r[None],True)
    if candidate.exists():
        archive(candidate.read_bytes(),candidate.parent/'archive')
    else:
        publish(m,st,candidate)
    at=lambda: deadline-time.monotonic()
    def checkpoint():
        st.save(statefile,m)
    # Grow the initial sample in small repeatable chunks and retain the cursor.
    while st.cursor < len(m.strata)*4 and at()>.35 and not STOP:
        q,d=m.strata[st.cursor%len(m.strata)]
        beta=(0.,1.,2.5,5.)[st.cursor//len(m.strata)]
        add_rows(st,q,draws(q,d,24,beta,80,st.rng))
        st.cursor+=1
    checkpoint()
    while at()>.55 and not STOP and st.cursor==4*len(m.strata):
        rng=st.rng
        q,d=m.strata[st.iteration%len(m.strata)]
        sample=draws(q,d,24,float(rng.choice([0.,.8,1.9,3.5,6.])),70,rng)
        if len(st.pool)<125000:
            add_rows(st,q,sample)
        rows=midpoint_adversaries(m.physical(st.w)[q],q,d,rng)
        add_rows(st,q,rows,True)
        recent=np.array([st.lookup[bytes([q])+r.tobytes()] for r in rows],dtype=int)
        # Archive separated profiles permanently. When they genuinely violate
        # the budget, their tangent planes join the protected working set.
        rv=m.evaluate(st.w,st.pool[recent],24)
        add_cut_batch(m,st,np.unique(recent[rv>U-.35]),st.w,True)
        full=st.iteration%9==0
        if full:
            ids=np.arange(len(st.pool))
        else:
            ids=np.unique(np.r_[st.hot,rng.choice(len(st.pool),min(500,len(st.pool)),replace=False),recent])
        if at()<.35 or STOP:
            break
        # Permit time limits inside large scans without losing stored rows/cuts.
        def scan(w,sweeps):
            vals=[]
            for off in range(0,len(ids),450):
                if at()<.3 or STOP:
                    return None
                vals.append(m.evaluate(w,st.pool[ids[off:off+450]],sweeps))
            return np.concatenate(vals)
        vals=scan(st.w,10 if full else 18)
        if vals is None:
            break
        select=ids[np.argsort(vals)[-min(len(vals),95):]]
        add_cut_batch(m,st,select,st.w)
        if full:
            # Revalidate the old incumbent as the pool grows.
            old=scan(st.best,10)
            if old is None:
                break
            oldhot=ids[np.argsort(old)[-min(len(ids),130):]]
            newhot=ids[np.argsort(vals)[-min(len(ids),130):]]
            proposals=[]
            for w,hot,allvalues in ((st.best,oldhot,old),(st.w,newhot,vals)):
                wr=np.rint(P*w)/P
                high=max(float(allvalues.max()),float(m.evaluate(wr,st.pool[hot],75).max()))
                high=max(high,float(norm_floor(m.physical(wr)[2],P)))
                score=m.actions@wr-.616*max(0.,high-U)
                proposals.append((score,high,wr.copy()))
            st.best_score,st.best_norm,st.best=max(proposals,key=lambda z:z[0])
            st.hot=np.unique(np.r_[oldhot,newhot,recent])
            st.cycles+=1
            estimate=publish(m,st,candidate)
            print(f"iteration {st.iteration}, profiles {len(st.pool)}, cuts {len(st.rhs)}, sampled estimate {estimate:.9f}, norm {st.best_norm:.5f}",flush=True)
        if at()<.3 or STOP:
            break
        solve_master(m,st,at()-.2)
        st.iteration+=1
        checkpoint()
    checkpoint()
    print(f"Saved iteration {st.iteration}, {len(st.pool)} profiles, {len(st.rhs)} cuts in {args.output}",flush=True)


if __name__=="__main__":
    main()

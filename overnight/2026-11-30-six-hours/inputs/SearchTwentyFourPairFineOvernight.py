"""Anytime constructive endpoint search for the fixed 24-pair filling problem.

Starts from the verified quarter-grid table. A search step uses signed phase
cuts on three nested grids. Every table promoted to verified.npz passes the
integer Gram test on all affected profiles. The compatible unchanged core is
inherited from VerifyTwentyFourPairInterior. All files are local.
"""
import argparse
import json
import os
import signal
import time
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog, OptimizeWarning
import VerifyTwentyFourPairQuarterGrid as seed

interior = seed.interior
grid = seed.grid
base = grid.base
N, P, U = 24, seed.P, seed.BUDGET
I, J = np.triu_indices(N, 1)
GAPS = J - I
SEED_ACTION = interior.ACTION + seed.INCREMENT
DEN = 2 * 96**2 * P
VERSION = "fine-grid-v1-2366241389"
DEADLINE = float("inf")
STOP = False


class TimeUp(Exception):
    pass


def check_time():
    if STOP or time.monotonic() >= DEADLINE:
        raise TimeUp()


def stop_signal(_sig, _frame):
    global STOP
    STOP = True


def write_npz(path, **data):
    temp = path.with_name("." + path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def report(out, **fields):
    with (out / "events.jsonl").open("a") as stream:
        stream.write(json.dumps({"time": time.time(), **fields}) + "\n")
    print(json.dumps(fields), flush=True)


def make_slots():
    slots = {q: np.zeros((N, q*N, q*N), np.int16) for q in (1, 2, 4)}
    action = [0]
    # Gaps beyond the stated reach keep the inherited weight.
    for q, low, high, reach in [(1,1,2,12), (2,0,2,12), (2,3,3,4),
                                (4,0,2,12), (4,3,3,2)]:
        size = q*N
        occupied = {}
        for d in range(1, N):
            if min(d, N-d) > reach:
                continue
            areas = grid.boundary_cells(size, q*d)
            for a, b in zip(*np.nonzero(areas)):
                depth = min(a,b,size-1-a,size-1-b)
                if low <= depth <= high:
                    key = grid.orbit(size,d,a,b)
                    if key not in occupied:
                        occupied[key] = len(action)
                        action.append(0)
                    k = occupied[key]
                    slots[q][d,a,b] = k
                    action[k] += (N-d)*int(areas[a,b])*(4//q)**2
    return slots, np.array(action, dtype=np.int64)


def signature(slots, q, depth):
    size = q*N
    a, b = np.indices((size,size))
    dist = np.minimum.reduce((a,b,size-1-a,size-1-b))
    return np.where(dist[None,:,:] == depth, slots[q], 0)


def quarter_transition(sig):
    """Quarter depth 3, with fine changes confined to gaps of at most two."""
    result = []
    for p in grid.representatives(2,1):
        check_time()
        lower, upper = np.maximum(3,2*p), np.minimum(92,2*p+1)
        extreme = (lower == 3) | (upper == 92)
        needed = np.logical_or.reduce([np.roll(extreme,j) for j in range(-2,3)])
        ids = np.flatnonzero(needed & (lower != upper))
        bits = (np.arange(2**len(ids))[:,None] >> np.arange(len(ids))) & 1
        lo = np.broadcast_to(lower,(len(bits),N)).copy()
        hi = np.broadcast_to(upper,lo.shape).copy()
        lo[:,ids] += bits.astype(lo.dtype)
        hi[:,ids] = lo[:,ids]
        a, b = lo[:,0], hi[:,0]
        keep = a <= b
        for j in range(1,N):
            a = np.maximum(lo[:,j], a-4)
            b = np.minimum(hi[:,j], b+4)
            keep &= a <= b
        rows = lo[keep & (a <= 96) & (b >= 88)]
        if len(rows):
            tags = sig[GAPS,rows[:,I],rows[:,J]]
            result.append(rows[np.unique(tags,axis=0,return_index=True)[1]])
    return np.vstack(result)


def affected_families(slots):
    # Every root with 96-bin depth below 4 lies in family 0. Remaining
    # roots have 48-bin depth >=2. For 48-bin depth 3, only the short
    # gaps need the extra child bits; all unit weights see a fixed parent.
    # For 48-bin depth >=4 the only remaining changes have unit depth 2.
    parts = []
    for root in (0,1,2):
        check_time()
        parts.append(grid.representatives(4,root))
    parts.append(quarter_transition(signature(slots,4,3)))
    check_time()
    yield 4, np.vstack(parts)
    check_time()
    yield 2, grid.representatives(2,2)
    check_time()
    yield 2, interior.transition_profiles(signature(slots,2,3))
    check_time()
    yield 1, grid.representatives(1,2)


class Family:
    def __init__(self, q, rows, tables, slots):
        self.old = tables[q][GAPS,rows[:,I],rows[:,J]].astype(np.int32)
        self.tags = []
        for step in (1,2,4):
            if step <= q:
                labels = rows // (q//step)
                self.tags.append(slots[step][GAPS,labels[:,I],labels[:,J]])

    def entries(self, ids, weights):
        values = self.old[ids].astype(np.int64)
        for tag in self.tags:
            values += weights[tag[ids]]
        return values


def matrices(upper):
    im = np.zeros((len(upper),N,N),dtype=np.int64)
    im[:,I,J], im[:,J,I] = -upper, upper
    return im


def cuts_for(fam, ids, weights, count, sweeps=45):
    im = matrices(fam.entries(ids,weights))
    m = 1j*im/P
    z = base.phase_iteration(m,base.seeds(len(ids),N,False,None),sweeps)
    v = (z[:,I].conj()*z[:,J]).sum(axis=2).imag
    return phase_cuts(fam,ids,weights,count,v)


def phase_cuts(fam,ids,weights,count,v):
    lhs = sp.csr_matrix((len(ids),count))
    for tags in fam.tags:
        tag = tags[ids]
        i, j = np.nonzero(tag)
        lhs += sp.coo_matrix((v[i,j],(i,tag[i,j])),shape=lhs.shape).tocsr()
    rhs = float(U) - np.sum(v*fam.old[ids],axis=1)/P
    excess = lhs @ (weights/P) - rhs
    return lhs, rhs, excess


def stronger_cut(fam, ix, weights, count):
    """A feasible SDP primal correlation from the smoothed dual diagonal."""
    ids = np.array([ix])
    m = 1j*matrices(fam.entries(ids,weights))[0]/P
    z = base.phase_iteration(m[None],base.seeds(1,N,False,None),90)[0]
    initial = (z.conj()*(m@z)).sum(axis=1).real
    d = base.tighten_diagonal(m,initial,.00025)
    x = np.linalg.inv(np.diag(d)-m)
    norm = np.sqrt(x.diagonal().real)
    x = x/(norm[:,None]*norm[None,:])
    return phase_cuts(fam,ids,weights,count,x[J,I].imag[None])


def propose(cuts, rhs, center, action, rng, radius):
    """A trust-region LP around the best verified weights, in physical units."""
    n = len(action)
    identity = sp.eye(n,format="csr")
    # Work with a step in physical units. Slot zero is always fixed.
    shift = center/P
    margin = rng.uniform(.15,.75)
    maxstep = np.full(n,radius)
    maxstep[0] = 0
    mat = sp.vstack((cuts,identity,-identity),format="csc")
    available = rhs-cuts@shift
    # A verified center can be exactly tight. Preserve its feasibility
    # when requesting a safety margin for newly screened candidates.
    headroom = np.maximum(0.,available-np.minimum(margin,.6*np.maximum(0.,available)))
    bound = np.r_[headroom,maxstep,maxstep]
    value = action.astype(float)/(2*96**2)
    # A small deterministic quadratic penalty resolves degenerate LP faces.
    try:
        import clarabel
    except ImportError:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",OptimizeWarning)
            result = linprog(-value,A_ub=cuts,b_ub=bound[:len(rhs)],
                             bounds=list(zip(-maxstep,maxstep)),method="highs",
                             options={"threads":1,"time_limit":max(.05, min(30,DEADLINE-time.monotonic()))})
        if not result.success:
            return None
        step = result.x
    else:
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        settings.time_limit = max(.05,min(30,DEADLINE-time.monotonic()))
        hessian = sp.eye(n,format="csc")*(.0004/radius)
        problem = clarabel.DefaultSolver(hessian,-value,mat,bound,
                    [clarabel.NonnegativeConeT(len(bound))],settings)
        result = problem.solve()
        if str(result.status) not in ("Solved","AlmostSolved"):
            return None
        step = np.array(result.x)
    proposed = center + np.rint(P*step).astype(np.int64)
    proposed[0] = 0
    return proposed


def exact_batch(fam, ids, weights):
    """Return the first unresolved row, or None after exact acceptance."""
    im = matrices(fam.entries(ids,weights))
    m = 1j*im/P
    z = base.seeds(len(ids),N,False,None)
    pending = np.arange(len(ids))
    limit = int(2*P*U)
    zero = np.zeros((N,N),dtype=np.int64)
    for sweeps in (16,50,90):
        check_time()
        if not len(pending):
            return None
        group = pending
        z[group] = base.phase_iteration(m[group],z[group],sweeps)
        d = np.maximum(0,np.ceil(P*(z[group].conj()*(m[group]@z[group])).sum(axis=2).real)).astype(np.int64)
        failed = []
        for j, diagonal in zip(group,d):
            pad = (limit-int(diagonal.sum()))//N
            # A lower SDP test expedites rejection of gross violations.
            if pad < -P//4:
                return int(ids[j])
            if pad >= 1:
                try:
                    if base.exact_gram(zero,im[j],diagonal+pad,.8):
                        continue
                except np.linalg.LinAlgError:
                    pass
            failed.append(j)
        pending = np.array(failed,dtype=int)
    for j in pending:
        check_time()
        try:
            base.check_family(zero,im[j:j+1],P,U,True,verbose=False)
        except (AssertionError,np.linalg.LinAlgError):
            return int(ids[j])
    return None


def physical_tables(weights, start, slots):
    unit = start[1] + weights[slots[1]]
    half = start[2] + interior.repeat_cells(unit-start[1]) + weights[slots[2]]
    quarter = start[4] + interior.repeat_cells(half-start[2]) + weights[slots[4]]
    return {1:unit,2:half,4:quarter}


def exact_action(table):
    total = sum((N-d)*int((grid.boundary_cells(96,4*d)*table[d]).sum()) for d in range(1,N))
    return Fraction(total,DEN)


def save_physical(path,status,weights,start,slots,action,estimated_excess):
    tables = physical_tables(weights,start,slots)
    assert exact_action(tables[4]) == action
    write_npz(path,status=status,version=VERSION,weights=weights,unit=tables[1],
              half=tables[2],quarter=tables[4],action_numerator=action.numerator,
              action_denominator=action.denominator,budget_numerator=U.numerator,
              budget_denominator=U.denominator,sampled_excess=estimated_excess)


def run(args):
    global DEADLINE
    DEADLINE = time.monotonic()+args.seconds
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    paths = {key:out/(key+".npz") for key in ("state","verified","sampled")}
    rng = np.random.default_rng(args.seed)
    slots, signal_action = make_slots()
    n = len(signal_action)
    start = dict(zip((1,2,4),seed.weight_tables()))
    verified = np.zeros(n,dtype=np.int64)
    candidate = verified.copy()
    cuts = sp.csr_matrix((0,n))
    rhs = np.empty(0)
    hot = [np.empty(0,dtype=int) for _ in range(4)]
    iteration, radius = 0,8.
    resume = Path(args.resume) if args.resume else paths["state"]
    if args.resume and resume.is_dir():
        resume = resume/"state.npz"
    if resume.exists():
        with np.load(resume,allow_pickle=False) as saved:
            if saved["version"].item()!=VERSION or len(saved["verified"])!=n:
                raise ValueError("Incompatible checkpoint")
            verified,candidate = saved["verified"],saved["candidate"]
            cuts = sp.csr_matrix((saved["data"],saved["indices"],saved["indptr"]),shape=(len(saved["rhs"]),n))
            rhs = saved["rhs"]
            iteration,radius = int(saved["iteration"]),float(saved["radius"])
            hot = [saved[f"hot{i}"] for i in range(4)]
            rng.bit_generator.state=json.loads(saved["rng"].item())
    elif args.resume:
        raise FileNotFoundError(resume)

    def action(weights):
        return SEED_ACTION + Fraction(int(signal_action@weights),DEN)

    def checkpoint():
        write_npz(paths["state"],version=VERSION,verified=verified,candidate=candidate,
                  data=cuts.data,indices=cuts.indices,indptr=cuts.indptr,rhs=rhs,
                  iteration=iteration,radius=radius,rng=json.dumps(rng.bit_generator.state),
                  **{f"hot{i}":indices for i,indices in enumerate(hot)})

    checkpoint()
    save_physical(paths["verified"],"verified",verified,start,slots,action(verified),0.)
    report(out,event="start",iteration=iteration,verified_area=float(action(verified)/U)*np.pi**2)
    families = []
    try:
        for q,rows in affected_families(slots):
            check_time()
            families.append(Family(q,rows,start,slots))
        report(out,event="profile_families",counts=[len(f.old) for f in families])
        while True:
            check_time()
            iteration += 1
            all_excess = []
            new_mat,new_rhs = [],[]
            for fi,fam in enumerate(families):
                check_time()
                total = len(fam.old)
                # Sorted rooted walks overrepresent hard almost-monotone
                # profiles near the start of a family.
                ids = np.unique(np.r_[hot[fi],np.arange(min(48,total)),
                            rng.choice(total,min(640,total),replace=False)])
                excesses = []
                for offset in range(0,len(ids),128):
                    check_time()
                    ix = ids[offset:offset+128]
                    mat,right,ex = cuts_for(fam,ix,candidate,n)
                    choose = np.argsort(ex)[-min(40,len(ex)):]
                    new_mat.append(mat[choose])
                    new_rhs.append(right[choose])
                    excesses.extend(ex)
                ex = np.array(excesses)
                hot[fi] = ids[np.argsort(ex)[-160:]]
                all_excess.append(ex.max())
            cuts = sp.vstack([cuts,*new_mat],format="csr")
            rhs = np.r_[rhs,np.concatenate(new_rhs)]
            if len(rhs)>16000:
                rank = np.maximum(cuts@(candidate/P)-rhs,cuts@(verified/P)-rhs)
                keep = np.unique(np.r_[np.argsort(rank)[-11500:],
                                   rng.choice(len(rhs),1500,replace=False)])
                cuts,rhs = cuts[keep],rhs[keep]
            exc = float(max(all_excess))
            a = action(candidate)
            score = float(a)*np.pi**2/(float(U)+max(0,exc))
            save_physical(paths["sampled"],"sampled",candidate,start,slots,a,exc)
            report(out,event="sampled",iteration=iteration,action=str(a),score=score,
                   sampled_excess=exc,verified_area=float(action(verified)/U)*np.pi**2)
            if a>action(verified) and exc<.25 and iteration%2==0:
                checkpoint()
                unresolved = None
                for fi,fam in enumerate(families):
                    # Revisit known hard rows before checking the remainder.
                    order = np.r_[hot[fi],np.setdiff1d(np.arange(len(fam.old)),hot[fi])]
                    for off in range(0,len(order),120):
                        check_time()
                        j = exact_batch(fam,order[off:off+120],candidate)
                        if j is not None:
                            unresolved=(fi,j)
                            break
                    if unresolved is not None:
                        break
                if unresolved is None:
                    verified = candidate.copy()
                    checkpoint()
                    save_physical(paths["verified"],"verified",verified,start,slots,a,0.)
                    report(out,event="verified",iteration=iteration,action=str(a),budget=str(U),
                           area=float(a/U)*np.pi**2)
                    radius = min(100.,radius*1.4)
                else:
                    fi,j=unresolved
                    try:
                        mat,right,_=stronger_cut(families[fi],j,candidate,n)
                    except (np.linalg.LinAlgError,FloatingPointError):
                        mat,right,_=cuts_for(families[fi],np.array([j]),candidate,n,150)
                    cuts = sp.vstack((cuts,mat),format="csr")
                    rhs=np.r_[rhs,right]
                    hot[fi]=np.unique(np.r_[hot[fi],j])
                    report(out,event="unverified",family=fi,row=j,iteration=iteration)
                    radius=max(.2,radius*.82)
            if exc>3:
                radius = max(.2,radius*.85)
            elif iteration%9==0:
                radius=min(80.,radius*1.3)
            check_time()
            proposal=propose(cuts,rhs,verified,signal_action,rng,radius)
            if proposal is None:
                # A lower screen can cut off the current center with the
                # requested margin. Use a smaller step and gather fresh cuts.
                radius=min(80.,max(1.,radius*1.3))
                candidate=verified.copy()
            elif exc>2 and iteration%3==0:
                candidate=np.rint((proposal+verified)/2).astype(np.int64)
            else:
                candidate=proposal
            checkpoint()
    except TimeUp:
        checkpoint()
        report(out,event="stopped",iteration=iteration,verified_area=float(action(verified)/U)*np.pi**2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--seconds",type=float,required=True)
    parser.add_argument("--seed",type=int,default=24)
    parser.add_argument("--resume",help="Checkpoint file or directory; defaults to OUTPUT/state.npz")
    options=parser.parse_args()
    if options.seconds<=0:
        parser.error("--seconds must be positive")
    signal.signal(signal.SIGTERM,stop_signal)
    signal.signal(signal.SIGINT,stop_signal)
    run(options)

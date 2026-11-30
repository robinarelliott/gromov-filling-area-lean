"""Single-threaded anytime search for exact 24-pair endpoint certificates.

Run with --output DIR --seconds N --seed S. The same directory resumes the
same run. For the stronger 6.069224503773 compact seed add --baseline compact. Use --verify CERTIFICATE.json to replay the affected-profile
verification. Unchanged profiles inherit the selected frozen certificate.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
             "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from fractions import Fraction
import hashlib
import json
from math import ceil, pi
from pathlib import Path
import signal
import subprocess
import sys
import time
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

import VerifyTwentyFourPairCompact as compact
import VerifyTwentyFourPairInterior as original
import VerifyTwentyFourPairPlanarEndpoint as seed_form
from VerifyTwentyFourPairPlanar import tight_gram

GRID, P, BUDGET = original.grid, original.P, original.BUDGET
BASE_ACTION = seed_form.ACTION
BASE_NAME = 'endpoint'
COMPACT_FILE = Path(__file__).resolve().with_name('TwentyFourPair6069224.json')


def choose_base(name):
    global BASE_NAME, BASE_ACTION, BUDGET
    BASE_NAME = name
    if name == 'compact':
        compact.load_certificate(COMPACT_FILE)
        BASE_ACTION, BUDGET = compact.ACTION, compact.BUDGET
    else:
        BASE_ACTION, BUDGET = seed_form.ACTION, original.BUDGET

FIRST, SECOND = np.triu_indices(24, 1)
GAPS = SECOND - FIRST
DIRECTIONS = (1, -1, 1j, -1j, .75+.75j, -.75-.75j, .75-.75j, -.75+.75j)
FILES = ("VerifyTwentyFourPairInterior.py", "VerifyTwentyFourPairPlanarEndpoint.py",
         "VerifyTwentyFourPairPlanar.py", "VerifyTwentyFourPairWide.py",
         "VerifyTwentyFourPairTwoGrid.py", "VerifyTwentyFourPair6017.py")


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def write_arrays(path, **arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def sha():
    parent = Path(__file__).resolve().parent
    files = FILES + (("VerifyTwentyFourPairCompact.py",COMPACT_FILE.name) if BASE_NAME=="compact" else ())
    return {f: hashlib.sha256((parent / f).read_bytes()).hexdigest() for f in files}


def seed_table(q):
    if BASE_NAME == 'compact':
        return compact.weight_tables()[48].repeat(q//2, 1).repeat(q//2, 2)
    table = original.weight_tables()[3]
    rows = np.vstack([GRID.representatives(2, k) for k in (0, 1)])
    keys = sorted({GRID.orbit(48, d, a, b) for row in rows
                   for d, a, b in zip(GAPS, row[FIRST], row[SECOND])
                   if min(a, b, 47-a, 47-b) <= 1})
    inc = dict(zip(keys, seed_form.INCREMENTS, strict=True))
    for d in range(1, 24):
        for a in range(48):
            for b in range(48):
                table[d, a, b] += inc.get(GRID.orbit(48, d, a, b), 0)
    return table.repeat(q//2, 1).repeat(q//2, 2)


def panel(q, depth):
    bins = q*24
    keys = set()
    surface = []
    for d in range(1, 24):
        area = GRID.boundary_cells(bins, q*d)
        for a, b in zip(*np.nonzero(area)):
            if min(a, b, bins-1-a, bins-1-b) <= depth:
                k = tuple(map(int, GRID.orbit(bins, d, a, b)))
                keys.add(k)
                surface.append((k, (24-d)*int(area[a, b])))
    keys = sorted(keys)
    lookup = {k: n+1 for n, k in enumerate(keys)}
    coeff = np.zeros(len(keys)+1, dtype=int)
    for k, value in surface:
        coeff[lookup[k]] += value
    slots = np.zeros((24, bins, bins), np.int16)
    outer = list(range(depth+1)) + list(range(bins-depth-1, bins))
    for d in range(1, 24):
        for a in outer:
            for b in range(bins):
                slots[d, a, b] = slots[d, b, a] = lookup.get(GRID.orbit(bins, d, a, b), 0)
    rows = np.vstack([GRID.representatives(q, k) for k in range(depth+1)])
    return keys, slots, coeff[1:] / (2.*bins*bins), rows


def get_gram(row, weights, repetitions, rank, rng, sweeps):
    h = np.zeros((len(row), 24, 24), complex)
    h[:, FIRST, SECOND] = -1j*weights
    h[:, SECOND, FIRST] = 1j*weights
    h = np.repeat(h, repetitions, axis=0)
    if rank == 3:
        z = original.base.seeds(len(h), 24, repetitions > 1, rng)
    else:
        z = np.exp(1j*rng.uniform(0, 2*pi, (len(h), 24, 1)))
    z = original.base.phase_iteration(h, z, sweeps)
    return (z[:, FIRST].conj()*z[:, SECOND]).sum(2).imag


def cuts(raw, sl, step, factor, rng, rank, repetitions, sweeps):
    current = factor*raw + np.r_[0., step][sl]
    det = get_gram(sl, current, repetitions, rank, rng, sweeps)
    aux = np.repeat(np.arange(len(raw)), repetitions)
    orig = (raw[aux]*det).sum(1)
    feat = np.zeros((len(aux), len(step)+1))
    np.add.at(feat, (np.arange(len(aux))[:, None], sl[aux]), det)
    feat = feat[:, 1:]
    return factor*orig + feat@step, np.c_[feat, orig/float(BUDGET)], float(BUDGET)-orig


def planar_row(imag, budget, rng):
    zero = np.zeros_like(imag)
    if tight_gram(zero, imag, P, budget):
        return True
    h = 1j*imag[None]/P
    z = original.base.phase_iteration(h, original.base.seeds(1, 24, True, rng), 150)[0]
    gram = z@z.conj().T
    proximity = np.argsort(abs(gram[FIRST, SECOND]))[:5]
    pairs = [(8,14), (10,21)] + [(FIRST[k], SECOND[k]) for k in proximity]
    for i, j in dict.fromkeys(pairs):
        for phase in DIRECTIONS:
            for strength in (2, 6, 18, 48):
                r, v = zero.copy(), imag.copy()
                r[i,j] = r[j,i] = round(P*strength*phase.real)
                v[i,j] += round(P*strength*phase.imag)
                v[j,i] -= round(P*strength*phase.imag)
                if tight_gram(r, v, P, budget + Fraction(15,16)*strength):
                    break
            else:
                break
        else:
            return True
    return False


def certify(table, rows, budget, rng):
    # A completed return True means each applicable profile has passed an
    # integer Gram or a planar sector proof. Any missing check rejects it.
    zero = np.zeros((24,24), np.int64)
    trace = int(2*P*budget)
    for offset in range(0, len(rows), 150):
        imag = -original.base.skew_matrices(table, rows[offset:offset+150])
        h = 1j*imag
        z = original.base.seeds(len(h),24,False,None)
        pending = np.arange(len(h))
        for sweeps in (18, 70, 150):
            ids = pending
            if not len(ids):
                break
            z[ids] = original.base.phase_iteration(h[ids]/P,z[ids],sweeps)
            d = np.maximum(0,np.ceil((z[ids].conj()*(h[ids]@z[ids])).sum(2).real)).astype(np.int64)
            next_ids = []
            for ix, diag in zip(ids,d):
                slack = (trace-int(diag.sum()))//24
                if slack > 0:
                    try:
                        if original.base.exact_gram(zero,imag[ix],diag+slack,.8):
                            continue
                    except np.linalg.LinAlgError:
                        pass
                next_ids.append(ix)
            pending = np.asarray(next_ids,dtype=int)
        for ix in pending:
            if not planar_row(imag[ix],budget,rng):
                return False
    return True


def report(table, q, budget):
    bins = 24*q
    total = sum((24-d)*int((GRID.boundary_cells(bins,q*d)*table[d]).sum())
                for d in range(1,24))
    action = Fraction(total, 2*bins*bins*P)
    ratio = action/budget
    return {"action": str(action), "budget": str(budget), "ratio": str(ratio),
            "area": float(ratio)*pi*pi}


def replay(cert):
    if cert["sources"] != sha():
        raise ValueError("The verifier input files differ from the frozen seed.")
    if not cert["weights"]:
        (compact.verify if BASE_NAME == "compact" else seed_form.verify)()
        return
    q, depth = cert["q"], cert["depth"]
    keys, slots, _, rows = panel(q, depth)
    values = {tuple(r[:3]):r[3] for r in cert["weights"]}
    if not set(values) <= set(keys):
        raise ValueError("Unrecognized orbit key.")
    table = seed_table(q) + np.r_[0, [values.get(k,0) for k in keys]][slots]
    budget = Fraction(cert["budget"])
    assert budget >= BUDGET and report(table,q,budget)["ratio"] == cert["ratio"]
    if not certify(table,rows,budget,np.random.default_rng(316)):
        raise AssertionError("Planar norm verification failed.")
    print(f"Exact replay passed for {len(rows)} profiles, area {cert['area']:.12f}.",flush=True)

def as_records(keys, values):
    return [[*key,int(value)] for key,value in zip(keys,values) if value]


def perform(output, seed, attempt):
    rng = np.random.default_rng(np.random.SeedSequence([seed,attempt]))
    # Each attempt revisits a different objective restriction, trust region or
    # resolution. The deeper profiles are included even in sampled attempts.
    menus = [(2,1),(4,1),(8,1),(4,0),(8,0),(2,2),(4,2),(8,2)]
    q,depth = menus[attempt % len(menus)]
    keys, slotgrid, coeff, rows = panel(q,depth)
    frozen = seed_table(q)
    n = len(keys)
    support = np.sort(rng.choice(n, max(8,round(n*rng.choice([.5,.72,1.]))),replace=False))
    trust = float(rng.choice([8,20,45,100,180]))
    rank = 1 if attempt % 3 != 1 else 3
    # LP separation alternates between actual planar witnesses and a stronger SDP
    # relaxation. Only the exact checker decides which bounds are promoted.
    target_steps = int(rng.integers(21,43))
    family = output/f"certified-q{q}-depth{depth}.json"
    archive = output/"optimizer.npz"
    idxfile = output/"optimizer.json"
    resumed = archive.exists() and idxfile.exists() and json.loads(idxfile.read_text())["attempt"] == attempt
    if resumed:
        with np.load(archive,allow_pickle=False) as saved:
            weight0, train, A, rhs, x = [saved[k] for k in ("weight0","train","A","rhs","x")]
            first = int(saved["step"])
            s = float(saved["s"])
            if "rng" in saved:
                rng.bit_generator.state = json.loads(str(saved["rng"]))
        last = json.loads(idxfile.read_text())
        print(f"Resuming attempt {attempt}, cut {first}.",flush=True)
    else:
        prior = json.loads(family.read_text()) if family.exists() else {"weights":[]}
        mapping = {tuple(r[:3]):r[3] for r in prior["weights"]}
        weight0 = np.array([mapping.get(k,0) for k in keys],dtype=np.int64)
        train = np.sort(rng.choice(len(rows),min(len(rows),720),replace=False))
        A, rhs = np.zeros((0,len(support)+1)), np.zeros(0)
        x = np.zeros(len(support)); s = 0.; first = 0
        last = {"attempt":attempt,"q":q,"depth":depth,"rank":rank,"trust":trust}
    working = frozen + np.r_[0,weight0][slotgrid]
    raw = working[GAPS[None,:],rows[:,FIRST],rows[:,SECOND]]/P
    family_action = Fraction(report(working,q,BUDGET)["action"])
    renumber = np.zeros(n+1,dtype=int);renumber[1+support] = np.arange(1,len(support)+1)
    label = renumber[slotgrid[GAPS[None,:],rows[:,FIRST],rows[:,SECOND]]]
    payoff = coeff[support]
    def persist(step):
        write_arrays(archive,weight0=weight0,train=train,A=A,rhs=rhs,x=x,s=s,step=step,
                     rng=json.dumps(rng.bit_generator.state))
        write_json(idxfile,{**last,"attempt":attempt,"step":step,"updated":time.time()})
    if not resumed:
        persist(0)
    for step in range(first,target_steps):
        # Fixed seeds per step make checkpoint resumption deterministic.
        cutrng = np.random.default_rng(np.random.SeedSequence([seed,attempt,step,681]))
        repetitions = 3 if rank==1 and len(train)<1500 else 1
        sc,f,b = cuts(raw[train],label[train],x,1+s/float(BUDGET),
                      cutrng,rank,repetitions,65 if step%7==0 else 32)
        take = np.arange(len(sc)) if step==0 else np.argsort(sc)[-min(45,len(sc)):]
        A = np.vstack([A,f[take]])
        rhs = np.r_[rhs,b[take]]
        # The final variable rescales the entire background. Transforming back
        # by 1/L permits the physical norm budget to vary with the coefficients.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",OptimizeWarning)
            sol = linprog(-np.r_[payoff,float(family_action/BUDGET)],A_ub=A,b_ub=rhs,
                          bounds=[(-trust,trust)]*len(x)+[(-70,0)],method="highs",
                          options={"threads":1})
        if not sol.success:
            print(f"LP ended with {sol.message}",flush=True)
            return
        x,s = sol.x[:-1],float(sol.x[-1])
        if len(rows)>len(train) and step%8==6:
            train = np.unique(np.r_[train,rng.choice(len(rows),min(70,len(rows)),replace=False)])
        if step%3==2 or step+1==target_steps:
            persist(step+1)
    factor = 1+s/float(BUDGET)
    finalists = []
    near = np.unique(np.r_[train,rng.choice(len(rows),min(1000,len(rows)),replace=False)])
    for amount in (.12,.30,.55,.80,1.):
        inc = np.zeros(n,dtype=np.int64)
        inc[support] = np.rint(P*amount*x/factor).astype(np.int64)
        total = weight0+inc
        table = frozen + np.r_[0,total][slotgrid]
        budget = float(BUDGET)
        for k in range(0,len(near),128):
            ids = near[k:k+128]
            wgt = table[GAPS[None,:],rows[ids[:,None],FIRST],rows[ids[:,None],SECOND]]/P
            det = get_gram(rows[ids],wgt,1,rank,rng,65)
            budget = max(budget,float(np.max((det*wgt).sum(1)))+.025)
        cap = max(BUDGET,Fraction(ceil(64*budget),64))
        details = report(table,q,cap)
        candidate = {"kind":"sampled","baseline":BASE_NAME,"sources":sha(),"seed":seed,"attempt":attempt,
                     "q":q,"depth":depth,"weights":as_records(keys,total),
                     "amount":amount,**details}
        finalists.append((details["area"],candidate,total,cap))
    finalists.sort(key=lambda entry:entry[0],reverse=True)
    write_json(output/"sampled-latest.json",finalists[0][1])
    print(f"Attempt {attempt}, {q=}, {depth=}, sampled best {finalists[0][0]:.10f}.",flush=True)
    old = json.loads(family.read_text()) if family.exists() else {"ratio":str(BASE_ACTION/BUDGET)}
    floor = Fraction(old["ratio"])
    for _, candidate, total, cap in finalists:
        table = frozen + np.r_[0,total][slotgrid]
        for margin in (Fraction(0), Fraction(1,4), Fraction(1)):
            allowed = cap + margin
            details = report(table,q,allowed)
            if Fraction(details["ratio"]) <= floor:
                break
            if not certify(table,rows,allowed,np.random.default_rng(316)):
                continue
            proof = {**candidate, **details, "kind":"exact","profile_count":len(rows)}
            write_json(output/f"certificate-{attempt:05d}.json",proof)
            write_json(family,proof)
            latest = json.loads((output/"certified.json").read_text())
            if Fraction(proof["ratio"]) > Fraction(latest["ratio"]):
                write_json(output/"certified.json",proof)
            print(f"Exact certificate, {len(rows)} profiles, {proof['area']:.12f}.",flush=True)
            return


def supervisor(output, seconds, seed):
    output.mkdir(parents=True,exist_ok=True)
    statefile = output/"state.json"
    if statefile.exists():
        state = json.loads(statefile.read_text())
        if state["seed"] != seed or state["sources"] != sha():
            raise ValueError("Resume requires the original seed and frozen verifier inputs.")
    else:
        state = {"seed":seed,"next_attempt":0,"sources":sha(),"status":"starting"}
        initial = {"kind":"inherited-exact","baseline":BASE_NAME,"sources":sha(),"weights":[],
                   "action":str(BASE_ACTION),"budget":str(BUDGET),"ratio":str(BASE_ACTION/BUDGET),
                   "area":float(BASE_ACTION/BUDGET)*pi*pi}
        write_json(output/"certified.json",initial)
        write_json(statefile,state)
    end = time.monotonic()+seconds
    child = None
    def stop_child():
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    def interrupted(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    try:
        while time.monotonic()<end:
            attempt = state["next_attempt"]
            state.update(status="running",updated=time.time())
            write_json(statefile,state)
            child = subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),
                                      "--output",str(output),"--seed",str(seed),"--baseline",BASE_NAME,"--attempt",str(attempt)])
            try:
                code = child.wait(timeout=max(.001,end-time.monotonic()))
            except subprocess.TimeoutExpired:
                break
            if code:
                state.update(status="worker-error",exit_code=code,updated=time.time())
                write_json(statefile,state)
                raise SystemExit(code)
            state["next_attempt"] += 1
            write_json(statefile,state)
    except KeyboardInterrupt:
        pass
    finally:
        stop_child()
        if state["status"] != "worker-error":
            state.update(status="paused",updated=time.time())
            write_json(statefile,state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--baseline",choices=("compact","endpoint"),default="endpoint")
    parser.add_argument("--seconds",type=float)
    parser.add_argument("--seed",type=int,default=1)
    parser.add_argument("--verify",type=Path)
    parser.add_argument("--attempt",type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    choose_base(args.baseline)
    if args.verify is not None:
        cert = json.loads(args.verify.read_text())
        choose_base(cert.get("baseline","endpoint"))
        replay(cert)
    elif args.output is None or args.seed<0:
        parser.error("provide --output DIR and a nonnegative --seed")
    elif args.attempt is not None:
        perform(args.output.resolve(),args.seed,args.attempt)
    elif args.seconds is None or args.seconds<=0:
        parser.error("provide a positive --seconds duration")
    else:
        supervisor(args.output.resolve(),args.seconds,args.seed)

"""Emit exact integer diagonals for the frozen 16-knot table, one shard per file."""
from pathlib import Path
import argparse
import hashlib
import numpy as np

def load_verifier():
    path = Path(__file__).with_name("VerifyTwentyFourPairFrozen16Uniform.py")
    if not path.is_file():
        path = path.parent.parent / path.name
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "3123766765162d297b389e6a90ed849d3f5cc4e81035221b48b63ac760bf7b8d":
        raise ValueError("Unexpected Appendix B verifier")
    # The published listing invokes verify() at the top level. Load its
    # definitions and enumerate the same families below to retain the witnesses.
    body, end = data.rsplit(b"\nverify()", 1)
    assert not end.strip()
    from types import ModuleType
    module = ModuleType("appendix_b")
    exec(compile(body, str(path), "exec"), module.__dict__)
    return module

def diagonals(v, table, rows, real, limit):
    n = rows.shape[1]
    imag = -v.skew_matrices(table, rows)
    rx = np.broadcast_to(real, imag.shape)
    x, y = v.init_int(len(rows), n)
    pending = np.arange(len(rows))
    out = np.zeros((len(rows), n),dtype=np.int64)
    for sweeps in (28,220,2400,18000):
        if not len(pending):
            break
        x[pending], y[pending] = v.isweeps(rx[pending], imag[pending], x[pending], y[pending], sweeps)
        a,b = v.matvec(rx[pending],imag[pending],x[pending],y[pending])
        d = np.maximum(0,((x[pending]*a+y[pending]*b).sum(2)+v.K//2)//v.K)
        d += ((limit-d.sum(1))//n)[:,None]
        accepted = v.schur(rx[pending],imag[pending],d)
        out[pending[accepted]] = d[accepted]
        pending = pending[~accepted]
    assert not len(pending) and np.all(out.sum(1)<=limit)
    return out

def main(output):
    v = load_verifier()
    tables = v.weight_tables()
    same,_ = v.core_blocks(tables[12])
    # These stronger auxiliary diagonals reproduce the archived witnesses.
    # Frozen16Repair proves this allowance dominates the invariant one.
    i = np.arange(12)
    gap = 2*i[None,:]+1-2*i[:,None]
    c = np.sign(gap)*tables[12][abs(gap),5,5]
    a = c[:,(0,6)]
    from math import isqrt
    s = isqrt(int(a[0]@a[0]))
    allowance = (a@a.T+s//2)//s+16*np.eye(12,dtype=np.int64)
    groups = [
        (48,tables[48],[(24,48,2,r,r) for r in range(4)],None,True),
        (24,tables[24],[(24,24,1,2,2)],None,True),
        (12,tables[12],[(24,24,1,3,3,2),(24,24,1,4,5,2)],None,False),
        (6,same,[(12,12,1,r,r) for r in (3,4,5)],allowance,False),
    ]
    output.mkdir(parents=True,exist_ok=True)
    for tag,table,runs,real,deduplicate in groups:
        path=output/f"band-{tag}.txt"
        tmp=path.with_suffix(".partial")
        count=0
        seen=set()
        with tmp.open("w") as f:
            for args in runs:
                n=args[0]
                i,j=np.triu_indices(n,1)
                ids=np.unique(table,return_inverse=True)[1].reshape(table.shape).astype(np.uint16)
                for rows in v.profiles(*args):
                    if deduplicate:
                        keep=[]
                        for t,sig in enumerate(ids[j-i,rows[:,i],rows[:,j]]):
                            key=sig.tobytes()
                            if key not in seen:
                                seen.add(key); keep.append(t)
                        rows=rows[keep]
                    for start in range(0,len(rows),160):
                        rs=rows[start:start+160]
                        re=np.zeros((n,n),dtype=np.int64) if real is None else real
                        ds=diagonals(v,table,rs,re,int(v.BUDGET*v.P*(2 if real is None else 1)))
                        for row,d in zip(rs.tolist(),ds.tolist()):
                            code=sum(a*64**k for k,a in enumerate(row))
                            print(code,*d,file=f)
                        count+=len(rs)
        assert count=={48:28260,24:24155,12:544419,6:4641}[tag]
        tmp.replace(path)
        print(f"Band {tag}: {count} witnesses",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

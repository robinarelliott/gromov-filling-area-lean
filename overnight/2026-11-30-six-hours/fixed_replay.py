"""Select high-action 24-pair trials and verify all bands in rational arithmetic."""
from fixed24 import *
from doubling import proposal,integer_witness,matrix
import argparse,json
def raw_check(table,rows,cap):
    # The explicit magnitude and shape checks bound the input to the C++ integer loop.
    assert table.shape==(24,48,48) and np.abs(table).max()<2**25 and rows.shape[1]==24
    assert 0<=rows.min()<=rows.max()<48
    lib=ctypes.CDLL(str(D/'verify24-safe.dylib'))
    p=ctypes.c_void_p
    lib.verify24.argtypes=[p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,p]
    trace=int(2*P*cap)
    remaining=np.arange(len(rows))
    t=np.ascontiguousarray(table,np.int64)
    for sweeps in (10,60):
        nos=[]
        for offset in range(0,len(remaining),50000):
            ids=remaining[offset:offset+50000]
            r=np.ascontiguousarray(rows[ids],np.uint8)
            out=np.zeros(len(r),np.uint8)
            lib.verify24(t.ctypes.data,r.ctypes.data,len(r),sweeps,trace,out.ctypes.data)
            nos.extend(ids[out==0])
        remaining=np.array(nos,int)
        print('exact Schur remaining',sweeps,len(remaining),flush=True)
        if not len(remaining):break
    return remaining
def validate(table,rows,cap,rescue):
    failures=raw_check(table,rows,cap)
    if len(failures) and not standalone_replay:
        path=FOLDER/'difficult.npy'
        old=np.load(path) if path.exists() else np.empty(0,int)
        hold=FOLDER/'difficult.pending.npy'
        np.save(hold,np.unique(np.r_[old,failures[:300]]));hold.replace(path)
    if len(failures)>50000:return None
    rng=np.random.default_rng(879)
    rng.shuffle(failures)
    best=cap
    for k in failures:
        w=matrix(table,rows[k])
        d,_=proposal(w,.001)
        if integer_witness(w,d,best):continue
        if not rescue:return None
        required=max(best,Fraction(int(np.ceil(16*(d.sum()/2+.13))),16))
        while not integer_witness(w,d,required):required+=1
        best=required
        if best>cap+90:return None
    return best
def structured(table):
    slot,c=design()
    base=weights()
    delta=table-base
    assert (delta[slot==0]==0).all()
    lookup=np.zeros(len(c)+1,np.int64)
    lookup[slot.ravel()]=delta.ravel()
    assert np.array_equal(lookup[slot],delta)
    return lookup[1:]
def save_or_test(src,rows,standalone=False):
    pref=FOLDER/'verified.json'
    base=weights()
    if standalone:
        record=json.loads(src.read_text())
        slot,_=design()
        table=base+np.r_[0,record['delta']][slot]
        cap=Fraction(record['budget'])
    else:
        f=np.load(src);table=f['table']
        cap=max(Fraction(parent.BUDGET),Fraction(int(np.ceil(float(f['high'])+3))))
    delta=structured(table)
    assert cap>=parent.BUDGET
    best=validate(table,rows,cap,not standalone)
    if best is None:return
    ratio=action(table)/best
    if standalone:
        assert str(ratio)==record['ratio']
        print('replayed',ratio,float(ratio)*pi*pi,flush=True)
        return
    print('exact complete',src.name,best,float(ratio)*pi*pi,flush=True)
    if ratio<=Fraction('591822619/962297856'):return
    if pref.exists() and ratio<=Fraction(json.loads(pref.read_text())['ratio']):return
    proof=dict(area=float(ratio)*pi*pi,ratio=str(ratio),budget=str(best),delta=delta.tolist(),profiles=len(rows),source=src.name)
    put(FOLDER/('proof-'+src.stem+'.json'),proof)
    put(pref,proof)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',type=Path)
    args=parser.parse_args()
    standalone_replay=bool(args.verify)
    pool=cases()
    if args.verify:save_or_test(args.verify,pool,True)
    else:
        tried=set()
        while time.time()<1796045240:
            choices=[]
            for f in FOLDER.glob('scan-*.npz'):
                if f.name not in tried:
                    try:
                        with np.load(f) as z:choices.append((float(z['ratio_est']),f))
                    except (OSError,ValueError):pass
            if not choices:
                time.sleep(30);continue
            score,f=max(choices)
            tried.add(f.name)
            prior=FOLDER/'verified.json'
            best=json.loads(prior.read_text())['area'] if prior.exists() else 6.069903501
            if score<best+.0006:continue
            print('checking',f.name,score,flush=True)
            save_or_test(f,pool)

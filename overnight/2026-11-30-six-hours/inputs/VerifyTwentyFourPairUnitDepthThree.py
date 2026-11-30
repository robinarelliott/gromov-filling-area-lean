"""Fixed 24-pair certificate refining the third unit band of the Interior certificate.

Run python3.11 -B VerifyTwentyFourPairUnitDepthThree.py. NumPy and SciPy are
the only external dependencies. The optional --check-inherited argument also
reruns the earlier certificate for the unchanged deeper profiles.
"""
from fractions import Fraction
from functools import lru_cache
from math import ceil, pi
import sys
import numpy as np
import VerifyTwentyFourPairInterior as inherited

grid, base, P = inherited.grid, inherited.base, inherited.P
ACTION = Fraction(73977053,12288)
BUDGET = 9789
RATIO = ACTION/BUDGET
DELTA = (
    -22557, -11131, -2921, -24580, 16807, -18647, -2530, -59246, -18094, -29851, 2269, -6444,
    22532, 16151, 8200, 57895, 19164, 29318, 23659, 2475, 16846, 9609, 106229, 37255,
    44614, -14517, -18889, -8895, -7402, -13246, -49463, -49312, -25413, -16373, -26582, 21149,
    1218, -13174, -18676, -396, -3438, -28749, -16536, -15425, 19119, -24302, 9250, 31307,
    10986, -16250, 23155, 11188, 12989, 19657, -27741, 24877, 5521, -20019, 4941, 7521,
    -24091, 23220, -9023, -7640, 31182, -6174, -36350, 11975, -4131, -7394, 24859, -94253,
    4131, 11256, -26912, 7522, 26898, -8655, -210, 10278, 23766, 59815, -15300, -25585,
    44739, 15300, 1769, 4292, -1539, -25381, -946, -44060, 22301, -73166, -12233, 17603,
    16251, -13169, 47451, -23231, 41305, 63314, 73301, 36437, 19009, 10937, -19189, -11677,
    20692, 19605, 9417, 9692, 12138, 29021, -12440, 11629, 4893, 12026, -33440, -44703,
    9, -13236, -24671, -8180, 22703, -8652, -11759, -3121, 3617, -28727, -21019, -5206,
    -15269, 4965, -18722, 7399, 22347, 10439, 2170, 21952, -5563, -4527, 6198, -24340,
    -15297, -264, -18221, -9512, -4124, 5393, -12657, 15244, -189, -3416, -11863, -12727,
    22195, -5530, 2930, 3839, -3081, -397, 16126, -3312, -5770, -5505, -18960, 10743,
    -3511, -6521, 11797, 6647, -2788, 11056, 5489, -1322, 11630, -7469, -2344, 5391,
    -10664, -7824, -1685, -10355, -6843, 5650, -4517, 10863, 1474, 644, -1067, -3903,
    -8674, 6214, 2795, -7094, -7137, -6547, 2710, 6197, -1238, -3058, 1366, -3736,
    -5079, -1874, 4002, 6572, 4772, 8303, 9438, 9484, -2997, -7055, -14305, 11584,
    -11038, 17619, -13706, -9833, 163, -14719, -20434, 4202, 9765, 12826, 12826, -895,
    13429, -1217, 17476, -15864, -4008, 3203, 3203, -2073, 9510, -17697, -2818, -6538,
    -18083, -32223, 86407, 39681, -26215, 24453, -24561, -23392, -23071, 27309, -31413, -57014,
    -31631, -9958, -5472, -18123, 35745, 38453, 4425, 26863, 7816, -3883, 14890, -29486,
    76579, 16509, 29267, 4094, 13164, 15605, -21271, 15306, -40421, 6900, 6820, 11633,
    8400, -17822, 18943, -17552, 13574, -29550, -22678, -25727, -25727, 16078, -45987, 4690,
    -43846, 89223, 20570, 24579, 10737, -12143, 53372, -3627, 2595, -63976, 4698, -13040,
    -9977, 9011, -51716, 16197, -22862, 50734, -13335, 10393,
)


def extra_slots(bins, depth, radius):
    q = bins//24
    slot = np.zeros((24,bins,bins),dtype=np.int16)
    keys = {}
    for d in range(1,24):
        if min(d,24-d)>radius:
            continue
        for a,b in zip(*np.nonzero(grid.boundary_cells(bins,q*d))):
            if min(a,b,bins-1-a,bins-1-b)!=depth:
                continue
            key=grid.orbit(bins,d,a,b)
            if key not in keys:
                keys[key]=len(keys)+1
            slot[d,a,b]=keys[key]
    return slot,len(keys)


def weight_tables():
    _,_,unit,half,near = inherited.weight_tables()
    u,uv = grid.parameter_table(1,1,grid.UNIT)
    h,hv = grid.parameter_table(2,0,grid.HALF)
    x,nx = extra_slots(48,3,4)
    f,nf = extra_slots(24,3,12)
    w=np.array(DELTA,dtype=np.int64)
    counts=[len(uv)-1,len(hv)-1,nx,nf]
    assert len(w)==sum(counts)==308
    du,dh,dx,df=(np.r_[0,t] for t in np.split(w,np.cumsum(counts)[:-1]))
    change=du[u]+df[f]
    fine=dh[h]+dx[x]
    assert not change[:,4:20,4:20].any()
    assert not fine[:,8:40,8:40].any()
    return unit+change,half+change.repeat(2,1).repeat(2,2)+fine,near+dx[x]


def shell_three():
    # A rooted unit-bin word begins at 3, ends at its opposite 20 after
    # 24 steps, stays in [3,20] and has successive differences at most one.
    @lru_cache(None)
    def ways(j,y):
        if j==24:
            return int(y==20)
        return sum(ways(j+1,k) for k in (y-1,y,y+1)
                   if 3<=k<=20 and abs(20-k)<=23-j)
    total=ways(0,3)
    assert total==1441640
    ids=np.arange(total,dtype=np.int64)
    rows=np.full((total,24),3,np.int8)
    current=rows[:,0].copy()
    for j in range(1,24):
        prev=current.copy()
        for y0 in np.unique(prev):
            y=int(y0)
            which=np.flatnonzero(prev==y)
            for k in (y-1,y,y+1):
                n=ways(j,k) if 3<=k<=20 else 0
                pick=ids[which]<n
                current[which[pick]]=k
                which=which[~pick]
                ids[which]-=n
            assert not len(which)
        rows[:,j]=current
    answer=[]
    for first in range(0,total,6000):
        r=rows[first:first+6000]
        dbl=np.c_[r,23-r]
        keep=np.ones(len(r),bool)
        for sign in (1,-1):
            for shift in range(48):
                ix=np.flatnonzero(keep & (dbl[:,shift]==3))
                if len(ix):
                    diff=dbl[ix[:,None],(shift+sign*np.arange(24))%48]-r[ix]
                    first_diff=np.argmax(diff!=0,axis=1)
                    keep[ix[diff[np.arange(len(ix)),first_diff]<0]]=False
        answer.append(r[keep])
    reps=np.concatenate(answer)
    assert reps.shape==(538340,24)
    return reps


def verify_rows(table,rows):
    # Floating point proposes a diagonal. Only the integer Gram comparison
    # inside base.exact_gram accepts a profile.
    limit=2*P*BUDGET
    real=np.zeros((24,24),np.int64)
    for first in range(0,len(rows),180):
        r=rows[first:first+180]
        imag=-base.skew_matrices(table,r)
        matrix=1j*imag
        z=base.seeds(len(r),24,False,None)
        todo=np.arange(len(r))
        initial=np.zeros((len(r),24),dtype=np.int64)
        for sweeps in (18,75,150):
            if not len(todo):
                break
            z[todo]=base.phase_iteration(matrix[todo]/P,z[todo],sweeps)
            dz=(z[todo].conj()*(matrix[todo]@z[todo])).sum(2).real
            ds=np.maximum(0,np.ceil(dz)).astype(np.int64)
            initial[todo]=ds
            nos=[]
            for j,d in zip(todo,ds):
                pad=(limit-int(d.sum()))//24
                if pad>=1:
                    try:
                        if base.exact_gram(real,imag[j],d+pad,.8):
                            continue
                    except np.linalg.LinAlgError:
                        pass
                nos.append(j)
            todo=np.asarray(nos,dtype=int)
        for j in todo:
            d=base.tighten_diagonal(matrix[j]/P,initial[j]/P,sm=.00025)
            d=np.ceil(d*P).astype(np.int64)
            d+=max(0,ceil(3.-np.linalg.eigvalsh(np.diag(d)-matrix[j])[0]))
            for pad in (0,2,6,16,64,256,1024):
                proposal=d+pad
                if int(proposal.sum())>limit:
                    break
                if base.exact_gram(real,imag[j],proposal,.8+pad/2):
                    break
            else:
                raise AssertionError("Integer Gram check failed")
            assert int(proposal.sum())<=limit
    print(f"Verified {len(rows)} profiles at budget {BUDGET}.",flush=True)


def verify():
    assert inherited.BUDGET<=BUDGET
    unit,half,near=weight_tables()
    s=sum((24-d)*int((grid.boundary_cells(48,2*d)*half[d]).sum())
          for d in range(1,24))
    assert Fraction(s,2*48**2*P)==ACTION
    verify_rows(half,grid.band_representatives(half,2,0))
    verify_rows(half,inherited.transition_profiles(near))
    verify_rows(unit,grid.band_representatives(unit,1,2))
    verify_rows(unit,shell_three())
    print(f"Area >= ({RATIO}) pi^2 = {float(RATIO)*pi*pi:.12f}...")


if __name__=="__main__":
    if "--check-inherited" in sys.argv[1:]:
        inherited.verify()
    verify()

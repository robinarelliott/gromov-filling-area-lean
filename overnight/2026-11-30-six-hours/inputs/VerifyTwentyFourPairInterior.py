"""Exact 24-pair filling-area certificate with an additional interior band.

Run alongside VerifyTwentyFourPairTwoGrid.py and VerifyTwentyFourPair6017.py.
"""
from fractions import Fraction
from functools import lru_cache
from math import ceil, pi

import numpy as np
import VerifyTwentyFourPairTwoGrid as grid

base = grid.base
N, P = grid.N, grid.P
ACTION = Fraction(591454897, 98304)
BUDGET = Fraction(5011729, 512)
RATIO = Fraction(591454897, 962251968)
CORE = (
    0, 0, -723752, -370423, -170878, -105156, -13821, -7962, -1292, -795,
    5735, 5619, 0, 0, -405071, -293763, -69859, -229534, -97065, -101528,
    9159, 3337, 7127, -2226, -977, 4789, -2985, -2864, 0, 0,
    2176, -41915, -2770, 29151, -80940, -37489, -52283, -88643, -9055, -17172,
    -33268, -37735, -18233, -26384, -28717, -24934, -36331, -37512, 0, 0,
    -7871, -71230, -40951, 28461, -91347, -60291, -39209, -17865, -23389, -28425,
    -15292, -5156, -13621, -32898, -2107, -8949, -18995, -30506, -3595, 3445,
    0, 0, -5682, -7680, 24929, 50459, 48795, -20037, 7920, 37210,
    36103, -5592, 589, 24849, 52701, 50557, 24300, 313, 47863, 76994,
    75048, 47883, 107565, 106351, 0, 49973, -36663, 27627, -4245, -56736,
    12128, -37181, -92424, -86959, -144387, -201549,
)
UNIT = (
    88179, 190054, 71072, 87903, -180139, -217057, -315729, 462751, 215468, 188201,
    119064, 431654, 272933, 136171, 61163, 11041, -65289, -120830, -213230, -205942,
    -153798, -73786, 23326, -75316, -100978, -81299, 54069, 180016, 183473, 4113,
    -122679, -104430, -27204, 5375, 5956, -97714, -4289, -86104, -53565, 33364,
    39788, 34856, 22841, -996, -21311, -9095, -43524, 41490, 52672, -19049,
    -16909, -45859, 1870, 25584, 48415, -48488, -16595, -117672, -53648, -14387,
    4962, -33963, -23005, -39790, -40430, 15321, -1522, 64426, 65346, 8549,
    -31248, 50736, 23864, 27724, 47620, -41771, -31351, -77259, -69058, -41773,
    65551, -24348, -18924, -34788, -68242, 14259, -43865, 33745, 58829, -22003,
    -65917, 16221, 14047, 57978, -44024, -9400, -96028, 47354, -25416, -20907,
)
HALF = (
    578166, 469513, 410094, 204903, -110745, -33124, -10951, -1282, -356434, 17442,
    -256701, -86391, 36064, 62938, -132129, 22028, 72277, 82570, 180419, -85472,
    200100, 324759, 8051, 141742, 34819, -174692, -59720, -44266, 14651, -119509,
    -186015, -156335, -164990, -183100, -122775, 75868, 105836, -60848, -45489, 16214,
    114192, 90953, 48442, 91809, 27527, 43608, -90494, -40051, 6256, -5479,
    15041, -93210, -28741, -12343, 8275, 72012, 35339, 34484, 12106, 16113,
    -24606, 30495, 7720, 16706, -153, -4689, -10056, 12131, -3115, -77587,
    6904, -87672, -55520, -16436, -17610, 36841, 40367, 13258, 30145, 29102,
    20561, 53851, 59410, 62904, 29946, -7321, -11969, -2308, 2968, -13113,
    -13194, -35763, -2796, -18762, -32230, 58719, 51949, 25085, 32401, -6887,
    10333, 29580, 42068, 57856, 44700, 5264, 1591, 4487, 12859, -68674,
    -53956, -41293, 34537, 30067,
)
WIDE = (
    88402, 109291, 749595, 458701, 212599, 130755, 237695, 71456, -7362, -28699,
    -53820, -28646, -36855, -70715, -4516, 32759, 35025, 34872, -48189, -67963,
    13209, -10519, -22876, -72825,
)
NEAR = (
    130046, 216477, -140471, -32542, -74669, -72801, 58706, -142156, 16800, 5357,
    149258, 63025, 63025, 36034, 21710, -16128, -56434, -133444, -55829, -43663,
    -43663, -22239, -58574,
)
ODD_GAPS = (
    -10310, 8722, -634, 14155, 4514, 7812,
)
INTERIOR = (
    26510, 59170, 241515, 98810, 113380, 267571, 119747, 90632, 97936,
    8062, 3679, 543, 7071, 26607, -12558, 1114, 15070, 12345,
    10066, 8907, -104231, 1933, -3275, -16945, -20780, -12507, -27249,
)


def repeat_cells(table):
    return table.repeat(2, axis=1).repeat(2, axis=2)


def extra_table(bins, gaps, depth, entries):
    """Expand the supplied orbit coefficients, indexed in first-encounter order."""
    table = np.zeros((N,bins,bins), dtype=np.int64)
    coefficients = {}
    for gap in gaps:
        if bins == 12:
            cells = grid.boundary_cells(24,gap).reshape(12,2,12,2).sum(axis=(1,3))
        else:
            cells = grid.boundary_cells(48,2*gap)
        for a,b in zip(*np.nonzero(cells)):
            if min(a,b,bins-1-a,bins-1-b) == depth:
                key = grid.orbit(bins,gap,a,b)
                if key not in coefficients:
                    coefficients[key] = entries[len(coefficients)]
                table[gap,a,b] = coefficients[key]
    assert len(coefficients) == len(entries)
    return table


def weight_tables():
    coarse, unit = grid.bulk_tables()
    original = base.COARSE_CELLS
    assert len(CORE) == len(original)
    assert all(x == 0 for (_,a,_,_),x in zip(original,CORE) if a == 0)
    change = base.cell_table(12, [(d,a,b,x) for (d,a,b,_),x in zip(original,CORE)])
    coarse += change
    for d in range(2,N,2):
        unit[d] += change[d//2].repeat(2,0).repeat(2,1)
    for d in range(1,N,2):
        unit[d] += ODD_GAPS[min(d,N-d)//2]
    shell = extra_table(12, range(1,24,2), 1, WIDE)
    shell += extra_table(12,range(1,24,2),2,INTERIOR)
    unit += repeat_cells(shell)
    deep = unit[:,::2,::2].copy()
    slots, values = grid.parameter_table(1,1,grid.UNIT)
    values[1:] += UNIT
    unit += values[slots]
    slots, values = grid.parameter_table(2,0,grid.HALF)
    values[1:] += HALF
    near = extra_table(48, (d for d in range(1,N) if min(d,N-d)<=4), 3, NEAR)
    half = repeat_cells(unit) + values[slots] + near
    return coarse,deep,unit,half,near


def core_allowance():
    # In the core both old gate indicators are 1 in every odd-gap entry.
    gains = [g+u+2*v+x for g,u,v,x in zip(base.GAP[::2],base.BOTH_INTERIOR,
                                          base.ONE_OR_BOTH_INTERIOR,ODD_GAPS)]
    scale = base.ROTATION_SCALE
    envelope = []
    for k in base.MODES:
        low = high = Fraction(0)
        for d in range(1,N,2):
            weight = Fraction(gains[min(d,N-d)//2],P)
            a,b = base.sin_bounds(k*d)
            low += min(a*weight,b*weight)
            high += max(a*weight,b*weight)
        envelope.append(Fraction(ceil(scale*max(abs(low),abs(high))),scale))

    row = []
    for d in range(12):
        low = high = Fraction(0)
        for k,gain in zip(base.MODES,envelope):
            a,b = base.sin_bounds(12+2*k*d)
            low += gain*a/6
            high += gain*b/6
        value = round(scale*(low+high)/2)
        assert max(abs(low*scale-value),abs(high*scale-value)) <= 1
        row.append(value)
    lag = np.abs(np.arange(12)[:,None]-np.arange(12))
    return np.asarray(row,dtype=np.int64)[lag] + 12*np.eye(12,dtype=np.int64)


def wide_profiles():
    # A unit label in [3,20] with root 3 must reach its antipodal label 20.
    # Record only its parent in the grid with 12 bins.
    result = []
    parent = [1]*N

    @lru_cache(None)
    def successors(j,low,high):
        left = max(3,low-1,20-(N-j))
        right = min(20,high+1)
        return [(p,max(2*p,left),min(2*p+1,right))
                for p in range(left//2,right//2+1) if left <= right]

    def extend(j,low,high):
        if j == N:
            if low <= 21 and high >= 19:
                result.append(parent.copy())
            return
        for p,a,b in successors(j,low,high):
            parent[j] = p
            extend(j+1,a,b)

    extend(1,3,3)
    rows = np.asarray(result,dtype=np.int8)
    doubled = np.c_[rows,11-rows]
    keep = np.ones(len(rows),dtype=bool)
    for step in (1,-1):
        for shift in range(2*N):
            ix = np.flatnonzero(keep & (doubled[:,shift] == 1))
            cols = (shift+step*np.arange(N))%(2*N)
            diff = doubled[ix[:,None],cols]-rows[ix]
            first = np.argmax(diff!=0,axis=1)
            keep[ix[diff[np.arange(len(ix)),first]<0]] = False
    assert len(rows) == 78704 and keep.sum() == 24430
    return rows[keep]


def interior_profiles():
    # A minimal lexicographic rotation starts where the coarse label first
    # drops to 2. Its unit label is 5 (the preceding coarse label is larger).
    # The enumeration below also includes unit root 4 for direct coverage.
    result = []
    for root in (4,5):
        finish = 23-root
        rows = np.array([[2]],dtype=np.int8)
        low = high = np.array([root],dtype=np.int8)
        for j in range(1,N):
            left = np.maximum(np.maximum(4,low-1),finish-(N-j))
            right = np.minimum(np.minimum(19,high+1),finish+(N-j))
            parts, lows, highs = [], [], []
            for p in range(2,10):
                a,b = np.maximum(left,2*p),np.minimum(right,2*p+1)
                use = np.flatnonzero(a <= b)
                parts.append(np.column_stack((rows[use],np.full(len(use),p,np.int8))))
                lows.append(a[use])
                highs.append(b[use])
            rows = np.concatenate(parts)
            low,high = np.concatenate(lows),np.concatenate(highs)
        keep = np.ones(len(rows),dtype=bool)
        for step in (1,-1):
            for shift in range(2*N):
                if step==1 and shift==0:
                    continue
                ix = np.flatnonzero(keep & (rows[:,shift%N] == (2 if shift<N else 9)))
                cols = (shift+step*np.arange(N))%(2*N)
                for j in range(1,N):
                    if not len(ix):
                        break
                    raw = rows[ix,cols[j]%N]
                    diff = (raw if cols[j]<N else 11-raw)-rows[ix,j]
                    keep[ix[diff<0]] = False
                    ix = ix[diff==0]
        result.append(rows[keep])
    rows = np.unique(np.vstack(result),axis=0)
    assert rows.shape == (519989,N)
    return rows


def transition_profiles(near):
    result = []
    for parent in grid.representatives(1,1):
        lower = np.maximum(3,2*parent)
        upper = np.minimum(44,2*parent+1)
        extreme = (lower == 3) | (upper == 44)
        needed = np.logical_or.reduce([np.roll(extreme,j) for j in range(-4,5)])
        indices = np.flatnonzero(needed & (lower != upper))
        bits = (np.arange(2**len(indices))[:,None] >> np.arange(len(indices))) & 1
        lo = np.broadcast_to(lower,(len(bits),N)).copy()
        hi = np.broadcast_to(upper,lo.shape).copy()
        lo[:,indices] += bits.astype(lo.dtype)
        hi[:,indices] = lo[:,indices]
        a,b = lo[:,0],hi[:,0]
        keep = a <= b
        for j in range(1,N):
            a,b = np.maximum(lo[:,j],a-2),np.minimum(hi[:,j],b+2)
            keep &= a <= b
        rows = lo[keep & (a <= 46) & (b >= 42)]
        if len(rows):
            # Unrecorded bits do not enter the matrix. All their coarser labels
            # are fixed by parent, and their anchors are out of range of near.
            changed = near[grid.GAPS,rows[:,grid.FIRST],rows[:,grid.SECOND]]
            indices = np.unique(changed,axis=0,return_index=True)[1]
            result.append(rows[indices])
    return np.vstack(result)


def check_profiles(table, rows, scale, real=None):
    """Construct diagonals in floating point and accept only exact integer Gram bounds."""
    size = rows.shape[1]
    divisor = scale if real is not None else 2*scale
    if real is None:
        real = np.zeros((size,size),dtype=np.int64)
    search_limit = 9783*divisor
    maximum = 0
    for offset in range(0,len(rows),180):
        batch = rows[offset:offset+180]
        imag = -base.skew_matrices(table,batch)*(scale//P)
        matrix = real + 1j*imag
        vectors = base.seeds(len(batch),size,False,None)
        pending = np.arange(len(batch))
        initial = np.zeros((len(batch),size),dtype=np.int64)
        for sweeps in (18,75,150):
            if not len(pending):
                break
            indices = pending
            vectors[indices] = base.phase_iteration(matrix[indices]/scale,vectors[indices],sweeps)
            product = vectors[indices].conj()*(matrix[indices]@vectors[indices])
            diagonal = np.maximum(0,np.ceil(product.sum(axis=2).real)).astype(np.int64)
            initial[indices] = diagonal
            failed = []
            for j,d in zip(indices,diagonal):
                pad = (search_limit-int(d.sum()))//size
                if pad >= 1:
                    try:
                        accepted = base.exact_gram(real,imag[j],d+pad,.8)
                    except np.linalg.LinAlgError:
                        accepted = False
                    if accepted:
                        maximum = max(maximum,int((d+pad).sum()))
                        continue
                failed.append(j)
            pending = np.asarray(failed,dtype=int)
        for j in pending:
            d = base.tighten_diagonal(matrix[j]/scale,initial[j]/scale,sm=.00025)
            d = np.ceil(d*scale).astype(np.int64)
            d += max(0,ceil(3.-np.linalg.eigvalsh(np.diag(d)-matrix[j])[0]))
            for pad in (0,2,6,16,64,256,1024):
                proposal = d+pad
                if base.exact_gram(real,imag[j],proposal,.8+pad/2):
                    maximum = max(maximum,int(proposal.sum()))
                    break
            else:
                raise AssertionError("No exact diagonal certificate found")
        assert Fraction(maximum,divisor) <= BUDGET, (offset,Fraction(maximum,divisor))
    print(f"Checked {len(rows)} profiles at norm budget {Fraction(maximum,divisor)}.",flush=True)


def verify():
    coarse,deep,unit,half,near = weight_tables()
    twice_action = 0
    for d in range(1,N):
        boundary = grid.boundary_cells(48,2*d)
        # Independent corner count for each half-grid cell of the parallelogram.
        i,j = np.indices((48,48))
        corners = sum(((abs(i+a-j-b)<=2*d) & (abs(i+a+j+b-48)<=48-2*d)).astype(int)
                      for a in (0,1) for b in (0,1))
        assert np.array_equal(boundary,np.maximum(0,corners-2))
        twice_action += (N-d)*int((half[d]*boundary).sum())
    action = Fraction(twice_action,2*48**2*P)
    assert action == ACTION and action/BUDGET == RATIO

    core = base.coarse_profiles()
    core = core[((3<=core)&(core<=8)).all(axis=1)]
    check_profiles(coarse,core,base.ROTATION_SCALE,core_allowance())
    check_profiles(deep,wide_profiles(),P)
    check_profiles(unit,grid.band_representatives(unit,1,2),P)
    check_profiles(half,transition_profiles(near),P)
    check_profiles(half,grid.band_representatives(half,2,0),P)
    check_profiles(deep,interior_profiles(),P)
    print(f"Area >= ({RATIO}) * pi^2 = {float(RATIO)*pi*pi:.12f}...")


if __name__ == "__main__":
    verify()

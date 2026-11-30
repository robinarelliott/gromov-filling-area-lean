"""Exact 24-pair filling-area certificate with a wider endpoint band.

Run alongside VerifyTwentyFourPairTwoGrid.py and VerifyTwentyFourPair6017.py.
"""
from fractions import Fraction
from functools import lru_cache
from math import ceil, pi

import numpy as np
import VerifyTwentyFourPairTwoGrid as grid

base = grid.base
N, P = grid.N, grid.P
ACTION = Fraction(196964589, 32768)
BUDGET = Fraction(9783)
RATIO = Fraction(65654863, 106856448)
CORE = (
    0, 0, -691063, -283237, -45342, -32713, -13352, -13835, -5898, 202,
    6151, 6056, 0, 0, -206154, -83619, -7164, 35522, 17117, -4323,
    17079, 11593, 13376, 7257, 8252, 10318, 9798, 9909, 0, 0,
    76263, 3214, 46116, 39194, 43327, 45896, 12469, -26372, 43886, 10363,
    -21602, -21697, -8030, -26430, -28781, -17250, -41199, -41360, 0, 0,
    -31024, -93081, -39514, 4089, -71473, -67824, -21495, -4636, -9179, -58673,
    -20522, -3893, -10584, -24452, 14876, 11175, -319, -9006, 18747, 23277,
    0, 0, -14161, -22798, 414, 35030, 3723, 4904, 21730, 42744,
    43083, 9776, 7261, 23551, 45112, 44150, 18181, -3676, 37222, 60423,
    56983, 31387, 85421, 85325, 0, 12705, -48429, 32410, -4184, -46603,
    20166, -20460, -60433, -56564, -103875, -150040,
)
UNIT = (
    119200, 205284, 81329, 85895, -203364, -255689, -295665, 349700, 172344, 176039,
    138062, 437509, 267590, 66580, 107196, 45656, -20968, -42538, -184339, -142249,
    -92917, -87, 3178, -58657, -114937, -93439, -10532, 97408, 60075, 27376,
    91429, -10354, 61352, 45529, 56076, -64614, -18727, -101353, -63473, 18948,
    -44609, -61739, -30161, -36102, -63273, -31723, 19005, 25055, 45692, -4247,
    -1115, -43955, -41747, -18152, 31106, -65193, -17687, -99380, -42633, -27185,
    -26101, -13862, 518, -15713, -41318, 20863, 29252, 70835, 80956, 26344,
    -21253, 54292, 24153, 30583, 65984, -31757, -53583, -89884, -83674, -47959,
    34258, -39306, -27127, -33770, -69135, 19133, -5561, 67914, 79143, 4915,
    -45937, 35904, 15374, 68216, -45370, -46042, -68336, 46135, -45998, -23580,
)
HALF = (
    502173, 528373, 317799, 263979, -63171, -15556, -7858, -20584, -337219, -8490,
    -197344, -56495, 1741, 6330, -173144, 26312, 45168, 97976, 180493, -119685,
    188432, 322781, -6309, 140024, 47353, -165704, -45114, -18497, 14115, -73428,
    -158286, -88223, -91302, -143960, -69923, 78936, 128087, -59468, -40657, 8248,
    66383, 67006, 22077, 26655, -18614, 71804, -74008, -15888, 3740, -67449,
    -32633, -116563, -69483, -18588, -12279, 21250, 8357, 15029, 5031, -11917,
    31539, 12004, 6663, 40430, 18085, -4948, 1728, 22391, 6588, -40351,
    -3264, -85837, -55349, -13626, -18811, 32764, 25246, 8308, 24827, 37095,
    61439, 52511, 60625, 79893, 51231, -4107, -8898, 17482, 11680, -10179,
    -41362, -43423, -17710, -23329, -40051, 51751, 51660, 20554, 40729, 11893,
    14041, 48115, 65399, 46873, 42856, -2502, 14020, -25, 10525, -50018,
    -32307, -31083, 41414, 18512,
)
WIDE = (
    103934, 78439, 650312, 244841, 119140, -50316, 38053, 32445, 6655, 37243,
    10569, 11487, -248, -25785, 1334, 39007, 35895, 33266, -31490, -46688,
    27143, 22381, 7847, -32183,
)
NEAR = (
    140406, 240117, -129579, -19036, -90950, -68043, 74140, -152931, 23264, -6417,
    143294, 47469, 47469, 11590, -22901, -4280, -42458, -117376, -30454, -13912,
    -13912, 5762, -17708,
)
ODD_GAPS = (
    -11471, 5319, -6047, 7100, -3701, -1004,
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
    core = core[((2<=core)&(core<=9)).all(axis=1)]
    imag = -base.skew_matrices(coarse,core)*(base.ROTATION_SCALE//P)
    base.check_family(core_allowance(),imag,base.ROTATION_SCALE,BUDGET,False)
    families = [(deep,wide_profiles()),(unit,grid.band_representatives(unit,1,2)),
                (half,transition_profiles(near)),(half,grid.band_representatives(half,2,0))]
    for table,rows in families:
        for j in range(0,len(rows),2048):
            imag = -base.skew_matrices(table,rows[j:j+2048])
            base.check_family(np.zeros((N,N),np.int64),imag,P,BUDGET,True,verbose=False)
        print(f"Checked {len(rows)} endpoint profiles.",flush=True)
    print(f"Area >= ({RATIO}) * pi^2 = {float(RATIO)*pi*pi:.12f}...")


if __name__ == "__main__":
    verify()

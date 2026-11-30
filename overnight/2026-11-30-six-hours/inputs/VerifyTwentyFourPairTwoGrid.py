"""Verify the two-grid 24-pair signed coarea certificate with NumPy and SciPy."""
from fractions import Fraction
from itertools import combinations_with_replacement
from math import pi

import numpy as np
import VerifyTwentyFourPair6017 as base

N = 24
P = base.WEIGHT_SCALE
BUDGET = Fraction(9783)
ACTION = Fraction(294414199, 49152)
PREVIOUS_RATIO = Fraction(235529921, 384687456)
FIRST, SECOND = np.triu_indices(N, 1)
GAPS = SECOND - FIRST

# One tuple per anchor gap 1,...,12. Within each tuple the cell orbits are
# sorted by their two canonical labels. All entries have denominator 2048.
# None repeats the preceding parameter in that row.
UNIT = (
    (1705008, 727300, 114739, 63405,),
    (-1707289, -385463, -1011344, 245088, 88443, 21923,),
    (167880, 245056, 199893, 75592, 404386, 182094, 188763, 8920,),
    (82444, 301103, -40914, -225508, -487537, -180640, -170026, None,
     -45031,),
    (-26332, -16242, 68115, -20819, 26421, 28593, 21288, -11205,
     -20236, -53014,),
    (39482, 226935, 204631, 38672, -152796, -102930, -87912, -68766,
     -77897, -21154,),
    (17025, -2264, -7598, 41293, 41767, 83874, 53794, 29044,
     43254, 4214,),
    (-172083, -58698, -1548, -86955, -17714, -56012, -44835, -25943,
     -59566, -35721,),
    (62231, -24273, -28126, 35645, -1570, 38565, -3593, -26063,
     8633, -19587,),
    (-2375, 67768, 115587, 63637, -33616, -33821, 7770, 35694,
     6942, -12516,),
    (61099, -9260, -28719, 36278, 12896, 50944, -5694, None,
     29454, 3601,),
    (-51918, 46157, -49685, -85209, -30444,),
)

HALF = (
    (7391649, 3163737, 7179168, 3968179, 2255108, 998767, 499247, 216219,),
    (-2878152, -1520816, -4137571, -2824239, -1589220, -1812809, -966574, -198020,
     -295826, None, -156571,),
    (708045, 394685, 261943, 385478, 192363, -104866, 78705, -117202,
     -48711, -22674, None, -30954,),
    (444429, 68424, 219466, 403182, 16357, -224828, -204765, 13758,
     None, 27266, None, -18381,),
    (273061, 259559, 7118, 184982, 219676, 61913, -42685, 67537,
     None, 20639, None, -6614,),
    (235074, 202047, 81622, 199161, 182900, 55429, -90536, -12948,
     None, -5297, None, -28742,),
    (111296, 142812, -33537, 64937, 84646, 3655, -12514, -6744,
     None, 12541, None, 7265,),
    (-88644, -65256, -200217, -136824, -63563, -115529, -50372, -24897,
     None, -21446, None, -47955,),
    (67859, 82173, -29152, 12704, 16394, -26108, -9915, -8378,
     None, -508, None, -17525,),
    (41536, 86831, -20720, 18458, 68161, 23955, -50941, -31907,
     None, -20427, None, -43014,),
    (98098, 57882, -14391, 28527, -1191, -42244, -11486, 5311,
     None, -10260, None, -15883,),
    (9854, -72435, -29755, -55460, -28964, None,),
)

def orbit(bins, gap, first, second):
    a, b = bins - 1 - first, bins - 1 - second
    return min((gap, first, second), (gap, second, first),
               (gap, a, b), (gap, b, a),
               (N-gap, second, a), (N-gap, a, second),
               (N-gap, b, first), (N-gap, first, b))


def boundary_cells(bins, gap_units):
    # Green's theorem along the four oriented sides, sampled at integer crossings.
    vertices = [(bins,bins-gap_units),(bins-gap_units,bins),(0,gap_units),
                (gap_units,0),(bins,bins-gap_units)]
    result = np.zeros((bins,bins), dtype=np.int16)
    indices = np.arange(bins)
    for (x,y),(xx,yy) in zip(vertices,vertices[1:]):
        dx,dy = int(np.sign(xx-x)),int(np.sign(yy-y))
        for _ in range(abs(xx-x)):
            a = (indices < x).astype(np.int16) + (indices < x+dx)
            result[:,min(y,y+dy)] += dy*a
            x,y = x+dx,y+dy
    return result


def parameter_table(q, minimum, weights):
    """Return the slot used by each cell and the vector of parameter values."""
    bins = q*N
    slots = np.zeros((N,bins,bins),dtype=np.int16)
    cells = []
    keys = [set() for _ in weights]
    for d in range(1,N):
        for a,b in zip(*np.nonzero(boundary_cells(bins,q*d))):
            if minimum <= min(a,b,bins-1-a,bins-1-b) < 3:
                key = orbit(bins,d,a,b)
                keys[key[0]-1].add(key)
                cells.append((d,a,b,key))
    values = [0]  # Unmodified cells always use slot zero.
    slot_for = {}
    for group, row in zip(keys,weights,strict=True):
        assert row[0] is not None
        for key, value in zip(sorted(group),row,strict=True):
            if value is not None:
                values.append(value)
            slot_for[key] = len(values)-1
    for d,a,b,key in cells:
        slots[d,a,b] = slot_for[key]
    return slots,np.asarray(values,dtype=np.int64)


def rooted(q, first):
    # Each nonnegative deficit is q minus the corresponding label increment.
    rows = []
    for picks in combinations_with_replacement(range(N), 2*first+1):
        deficits = np.bincount(picks, minlength=N)
        if np.max(deficits) > 2*q:
            continue
        labels = first + np.r_[0, np.cumsum(q-deficits)[:-1]]
        if min(labels.min(), N*q-1-labels.max()) == first:
            rows.append(labels)
    return np.array(rows, dtype=np.int16)


def representatives(q, first):
    rows = rooted(q, first)
    doubled = np.concatenate((rows, N*q-1-rows), axis=1)
    keep = np.ones(len(rows), dtype=bool)
    for step in (1, -1):
        for shift in range(2*N):
            which = np.flatnonzero(keep & (doubled[:,shift] == first))
            if not len(which):
                continue
            columns = (shift + step*np.arange(N)) % (2*N)
            diff = doubled[which[:, None],columns] - rows[which]
            first_diff = np.argmax(diff != 0, axis=1)
            keep[which[diff[np.arange(len(which)), first_diff] < 0]] = False
    return rows[keep]


def bulk_tables():
    # Even gaps stay in a 12-anchor block. Odd gaps use the three Fourier terms.
    coarse = base.cell_table(base.BLOCK, base.COARSE_CELLS)
    for d in range(1,base.BLOCK):
        coarse[d] += base.GAP[2*min(d,base.BLOCK-d)-1]
    parent = np.arange(N)//2
    gate = ((2 <= parent) & (parent <= 9)).astype(np.int64)
    bulk = np.zeros((N,N,N),dtype=np.int64)
    for d in range(1,N):
        gap = min(d,N-d)
        if d%2 == 0:
            bulk[d] = coarse[d//2,parent[:,None],parent]
        else:
            bulk[d] = (base.GAP[gap-1] + base.BOTH_INTERIOR[gap//2]*np.outer(gate,gate)
                       + base.ONE_OR_BOTH_INTERIOR[gap//2]*(gate[:,None]+gate))
    return coarse,bulk


def verify_core(coarse):
    profiles = base.coarse_profiles()
    profiles = profiles[np.all((1 <= profiles) & (profiles <= 10), axis=1)]
    real = base.rotation_allowances(profiles)
    imag = -base.skew_matrices(coarse, profiles)
    assert base.ROTATION_SCALE % P == 0
    imag *= base.ROTATION_SCALE // P
    base.check_family(real, imag, base.ROTATION_SCALE, BUDGET, False)
    return len(profiles)


def band_representatives(signature, q, start):
    """These profile representatives work for every choice of the free weights."""
    seen = set()
    result = []
    for first in range(start,3):
        rows = representatives(q,first)
        for offset in range(0,len(rows),256):
            chunk = rows[offset:offset+256]
            upper = signature[GAPS,chunk[:,FIRST],chunk[:,SECOND]]
            for profile, row in zip(chunk,upper):
                key = row.tobytes()
                if key not in seen:
                    seen.add(key)
                    result.append(profile.copy())
    return np.asarray(result)


def verify_band(table, profiles):
    real = np.zeros((N,N),dtype=np.int64)
    for offset in range(0,len(profiles),2048):
        rows = profiles[offset:offset+2048]
        upper = table[GAPS,rows[:,FIRST],rows[:,SECOND]]
        imaginary = np.zeros((len(rows),N,N),dtype=np.int64)
        imaginary[:,FIRST,SECOND] = -upper
        imaginary[:,SECOND,FIRST] = upper
        base.check_family(real, imaginary, P, BUDGET, True)


def main():
    coarse, bulk = bulk_tables()
    unit_slot, unit_value = parameter_table(1, 1, UNIT)
    half_slot, half_value = parameter_table(2, 0, HALF)
    unit = bulk + unit_value[unit_slot]
    half = unit.repeat(2,axis=1).repeat(2,axis=2) + half_value[half_slot]
    twice_action = sum((N-d)*int((half[d]*boundary_cells(2*N,2*d)).sum())
                       for d in range(1,N))
    action = Fraction(twice_action,2*(2*N)**2*P)
    assert action == ACTION and action/BUDGET >= PREVIOUS_RATIO

    # A mixed-radix encoding of (fixed bulk weight, unit slot, half slot).
    # Equality of these integers implies equality for all free coefficients.
    radix1,radix2 = len(unit_value),len(half_value)
    assert (int(np.abs(bulk).max())+1)*radix1*radix2 < 2**63
    unit_signature = bulk*radix1 + unit_slot
    half_signature = unit_signature.repeat(2,axis=1).repeat(2,axis=2)*radix2 + half_slot
    unit_profiles = band_representatives(unit_signature,1,1)
    half_profiles = band_representatives(half_signature,2,0)
    assert (len(unit_profiles),len(half_profiles)) == (28713,2952)

    cores = verify_core(coarse)
    verify_band(unit,unit_profiles)
    verify_band(half,half_profiles)
    print(f"Verified {cores} core profiles and {len(unit_profiles)+len(half_profiles)} endpoint matrices.")
    print(f"Area >= ({action/BUDGET}) * pi^2 = {float(action/BUDGET)*pi*pi:.12f}...")


if __name__ == "__main__":
    main()

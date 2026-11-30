"""Reproduce the 24-pair nested distance-bin certificate.

Run beside VerifyTwentyFourPair6017.py with Python 3, NumPy and SciPy.
"""
from fractions import Fraction
from itertools import combinations_with_replacement
from math import pi

import VerifyTwentyFourPair6017 as base
import numpy as np

N = 24
P = base.WEIGHT_SCALE
FIRST, SECOND = np.triu_indices(N, 1)
GAPS = SECOND - FIRST
BUDGET = Fraction(20035805, 2048)
EXPECTED_ACTION = Fraction(1177649605, 196608)
EXPECTED_RATIO = Fraction(235529921, 384687456)
DECIMAL_LOWER = Fraction(6042794244, 10**9)
EXPECTED_COUNTS = (36092, 48950, 1312,)

# At each scale the dictionary gives the integer numerator of each cell orbit.
LAYERS = (
    (1, 3, {
        (1, 0, 0): 215443, (1, 0, 1): 343932, (1, 1, 1): 460723,
        (1, 1, 2): 222380, (1, 2, 2): 114739, (1, 2, 3): 63405,
        (2, 0, 1): -429707, (2, 0, 2): -212857, (2, 1, 1): -894714,
        (2, 1, 2): -403222, (2, 1, 3): -80165, (2, 2, 2): 245088,
        (2, 2, 3): 88443, (2, 2, 4): 21923, (3, 0, 2): 189953,
        (3, 0, 3): -16299, (3, 1, 1): 489368, (3, 1, 2): 394611,
        (3, 1, 3): 105408, (3, 1, 4): 10229, (3, 2, 2): 402158,
        (3, 2, 3): 182094, (3, 2, 4): 188763, (3, 2, 5): 8920,
        (4, 0, 3): 24704, (4, 0, 4): -1230, (4, 1, 2): -72155,
        (4, 1, 3): -116063, (4, 1, 4): -52263, (4, 1, 5): -63935,
        (4, 2, 2): -177367, (4, 2, 3): -181328, (4, 2, 4): -170026,
        (4, 2, 5): -170026, (4, 2, 6): -45031, (5, 0, 4): -8723,
        (5, 0, 5): 46199, (5, 1, 3): -2994, (5, 1, 4): 14290,
        (5, 1, 5): 160929, (5, 1, 6): 17973, (5, 2, 2): 26421,
        (5, 2, 3): 23435, (5, 2, 4): 21288, (5, 2, 5): -11205,
        (5, 2, 6): -20236, (5, 2, 7): -53014, (6, 0, 5): 12782,
        (6, 0, 6): -7193, (6, 1, 4): 29610, (6, 1, 5): 16333,
        (6, 1, 6): 35248, (6, 1, 7): 45402, (6, 2, 3): -31932,
        (6, 2, 4): -637, (6, 2, 5): -87912, (6, 2, 6): -68766,
        (6, 2, 7): -77897, (6, 2, 8): -21154, (7, 0, 6): -15462,
        (7, 0, 7): -4541, (7, 1, 5): -30266, (7, 1, 6): 17463,
        (7, 1, 7): 9635, (7, 1, 8): 36568, (7, 2, 4): 18775,
        (7, 2, 5): 84047, (7, 2, 6): 53794, (7, 2, 7): 29044,
        (7, 2, 8): 43254, (7, 2, 9): 4214, (8, 0, 7): -5332,
        (8, 0, 8): -17811, (8, 1, 6): -749, (8, 1, 7): -31660,
        (8, 1, 8): -33422, (8, 1, 9): -12694, (8, 2, 5): 8187,
        (8, 2, 6): -56012, (8, 2, 7): -44835, (8, 2, 8): -25943,
        (8, 2, 9): -59566, (8, 2, 10): -35721, (9, 0, 8): -3184,
        (9, 0, 9): 4178, (9, 1, 7): 57472, (9, 1, 8): 1743,
        (9, 1, 9): 4344, (9, 1, 10): 26966, (9, 2, 6): -1570,
        (9, 2, 7): 38565, (9, 2, 8): -3593, (9, 2, 9): -26063,
        (9, 2, 10): 8633, (9, 2, 11): -19587, (10, 0, 9): -13306,
        (10, 0, 10): 1195, (10, 1, 8): 1885, (10, 1, 9): -33103,
        (10, 1, 10): -17563, (10, 1, 11): 29944, (10, 2, 7): -34965,
        (10, 2, 8): -33821, (10, 2, 9): 7770, (10, 2, 10): 35694,
        (10, 2, 11): 6942, (10, 2, 12): -12516, (11, 0, 10): 20506,
        (11, 0, 11): 7329, (11, 1, 9): 62014, (11, 1, 10): 20617,
        (11, 1, 11): 1158, (11, 1, 12): 51778, (11, 2, 8): 12896,
        (11, 2, 9): 50944, (11, 2, 10): -5694, (11, 2, 11): -5694,
        (11, 2, 12): 29454, (11, 2, 13): 3601, (12, 0, 11): -16463,
        (12, 1, 10): -25345, (12, 1, 11): -26030, (12, 2, 9): -49685,
        (12, 2, 10): -85209, (12, 2, 11): -30444,
    }),
    (2, 3, {
        (1, 0, 1): 1304335, (1, 0, 2): 368916, (1, 1, 1): 1091854,
        (1, 1, 2): 1173358, (1, 1, 3): -539713, (1, 2, 2): 998767,
        (1, 2, 3): 499247, (1, 2, 4): 216219, (2, 0, 3): -93956,
        (2, 0, 4): -353545, (2, 1, 2): -1390239, (2, 1, 3): -76907,
        (2, 1, 4): -393277, (2, 1, 5): -616866, (2, 2, 2): -966574,
        (2, 2, 3): -198020, (2, 2, 4): -295826, (2, 2, 5): -295826,
        (2, 2, 6): -156571, (3, 0, 5): 666295, (3, 0, 6): 383288,
        (3, 1, 4): 220193, (3, 1, 5): 343728, (3, 1, 6): 180966,
        (3, 1, 7): -116263, (3, 2, 3): 78705, (3, 2, 4): -117202,
        (3, 2, 5): -48711, (3, 2, 6): -22674, (3, 2, 7): -22674,
        (3, 2, 8): -30954, (4, 0, 7): 87422, (4, 0, 8): 119726,
        (4, 1, 6): -137541, (4, 1, 7): 46175, (4, 1, 8): 67659,
        (4, 1, 9): -173526, (4, 2, 5): -204765, (4, 2, 6): 13758,
        (4, 2, 7): 13758, (4, 2, 8): 27266, (4, 2, 9): 27266,
        (4, 2, 10): -18381, (5, 0, 9): 143679, (5, 0, 10): 131287,
        (5, 1, 8): -122264, (5, 1, 9): 55600, (5, 1, 10): 91404,
        (5, 1, 11): -66359, (5, 2, 7): -42685, (5, 2, 8): 67537,
        (5, 2, 9): 67537, (5, 2, 10): 20639, (5, 2, 11): 20639,
        (5, 2, 12): -6614, (6, 0, 11): 55805, (6, 0, 12): 55959,
        (6, 1, 10): -97647, (6, 1, 11): 19892, (6, 1, 12): 36812,
        (6, 1, 13): -90659, (6, 2, 9): -90536, (6, 2, 10): -12948,
        (6, 2, 11): -12948, (6, 2, 12): -5297, (6, 2, 13): -5297,
        (6, 2, 14): -28742, (7, 0, 13): 68227, (7, 0, 14): 82838,
        (7, 1, 12): -76606, (7, 1, 13): 21868, (7, 1, 14): 24672,
        (7, 1, 15): -56319, (7, 2, 11): -12514, (7, 2, 12): -6744,
        (7, 2, 13): -6744, (7, 2, 14): 12541, (7, 2, 15): 12541,
        (7, 2, 16): 7265, (8, 0, 15): 1435, (8, 0, 16): -30844,
        (8, 1, 14): -110138, (8, 1, 15): -46745, (8, 1, 16): -29151,
        (8, 1, 17): -81117, (8, 2, 13): -50372, (8, 2, 14): -24897,
        (8, 2, 15): -24897, (8, 2, 16): -21446, (8, 2, 17): -21446,
        (8, 2, 18): -47955, (9, 0, 17): 72513, (9, 0, 18): 87521,
        (9, 1, 16): -24498, (9, 1, 17): 17358, (9, 1, 18): 21742,
        (9, 1, 19): -20760, (9, 2, 15): -9915, (9, 2, 16): -8378,
        (9, 2, 17): -8378, (9, 2, 18): -508, (9, 2, 19): -508,
        (9, 2, 20): -17525, (10, 0, 19): -2360, (10, 0, 20): 7577,
        (10, 1, 18): -64616, (10, 1, 19): -25438, (10, 1, 20): -11093,
        (10, 1, 21): -55299, (10, 2, 17): -50941, (10, 2, 18): -31907,
        (10, 2, 19): -31907, (10, 2, 20): -20427, (10, 2, 21): -20427,
        (10, 2, 22): -43014, (11, 0, 21): 94543, (11, 0, 22): 68559,
        (11, 1, 20): -17946, (11, 1, 21): 24972, (11, 1, 22): 9486,
        (11, 1, 23): -31567, (11, 2, 19): -11486, (11, 2, 20): 5311,
        (11, 2, 21): 5311, (11, 2, 22): -10260, (11, 2, 23): -10260,
        (11, 2, 24): -15883, (12, 0, 23): 7203, (12, 1, 22): -75086,
        (12, 1, 23): -32406, (12, 2, 21): -55460, (12, 2, 22): -28964,
        (12, 2, 23): -28964,
    }),
    (4, 2, {
        (1, 0, 3): 14679, (1, 0, 4): 37767, (1, 1, 2): 22057,
        (1, 1, 3): 18283, (1, 1, 4): 50827, (1, 1, 5): 23921,
        (2, 0, 7): -71210, (2, 0, 8): -12734, (2, 1, 6): -62122,
        (2, 1, 7): -69021, (2, 1, 8): -15113, (2, 1, 9): -20951,
        (3, 0, 11): 11563, (3, 0, 12): -16863, (3, 1, 10): -4604,
        (3, 1, 11): 1051, (3, 1, 12): -29098, (3, 1, 13): -5903,
        (4, 0, 15): -3914, (4, 0, 16): 10, (4, 1, 14): 12600,
        (4, 1, 15): 2319, (4, 1, 16): -211, (4, 1, 17): -122,
        (5, 0, 19): 15102, (5, 0, 20): 11145, (5, 1, 18): 9206,
        (5, 1, 19): -7587, (5, 1, 20): -1127, (5, 1, 21): 1427,
        (6, 0, 23): -1394, (6, 0, 24): -8799, (6, 1, 22): -8408,
        (6, 1, 23): 13412, (6, 1, 24): 892, (6, 1, 25): -5569,
        (7, 0, 27): -4252, (7, 0, 28): 2270, (7, 1, 26): 815,
        (7, 1, 27): -1848, (7, 1, 28): -3086, (7, 1, 29): 546,
        (8, 0, 31): 9361, (8, 0, 32): -8223, (8, 1, 30): 4696,
        (8, 1, 31): 7334, (8, 1, 32): -1417, (8, 1, 33): -2244,
        (9, 0, 35): -198, (9, 0, 36): -4168, (9, 1, 34): 3702,
        (9, 1, 35): 3431, (9, 1, 36): 4998, (9, 1, 37): -698,
        (10, 0, 39): 6834, (10, 0, 40): 5599, (10, 1, 38): 2330,
        (10, 1, 39): -2933, (10, 1, 40): -1832, (10, 1, 41): 4459,
        (11, 0, 43): -728, (11, 0, 44): 642, (11, 1, 42): 5334,
        (11, 1, 43): 8754, (11, 1, 44): 3282, (11, 1, 45): 3254,
        (12, 0, 47): 4769, (12, 1, 46): 5240, (12, 1, 47): 7003,
    }),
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


def correction(q, depth, entries):
    bins = N*q
    table = np.zeros((N, bins, bins), dtype=np.int64)
    twice_action = 0
    keys_seen = set()
    for d in range(1, N):
        boundary = boundary_cells(bins,q*d)
        for a in range(bins):
            for b in range(bins):
                if min(a, b, bins-1-a, bins-1-b) >= depth:
                    continue
                inside = sum(abs(x-y) <= q*d and abs(x+y-bins) <= q*(N-d)
                             for x in (a, a+1) for y in (b, b+1))
                doubled_area = max(0, inside-2)
                assert doubled_area == boundary[a,b]
                if doubled_area:
                    key = orbit(bins, d, a, b)
                    keys_seen.add(key)
                    weight = entries.get(key, 0)
                    table[d, a, b] = weight
                    twice_action += (N-d)*doubled_area*weight
    assert set(entries) <= keys_seen
    return table, Fraction(twice_action, 2*bins*bins*P)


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


def verify_batch(upper):
    count = len(upper)
    imaginary = np.zeros((count,N,N), dtype=np.int64)
    imaginary[:,FIRST,SECOND] = -upper
    imaginary[:,SECOND,FIRST] = upper
    real = np.zeros((N,N), dtype=np.int64)
    # The floating-point proposal is accepted only after an integer Gram check.
    h = 1j*imaginary
    z = base.phase_iteration(h/P, base.seeds(count, N, False, None), 30)
    diagonal = np.maximum(0, np.ceil((np.conj(z)*(h@z)).sum(axis=2).real)).astype(np.int64)
    residual = -h
    k = np.arange(N)
    residual[:,k,k] += diagonal
    shift = np.maximum(0, np.ceil(4. - np.linalg.eigvalsh(residual)[:,0])).astype(np.int64)
    diagonal += shift[:,None]
    limit = 2*BUDGET*P
    failed = []
    for index, diag in enumerate(diagonal):
        if int(diag.sum()) > limit or not base.exact_gram(real, imaginary[index], diag, 2.):
            failed.append(index)
    return imaginary[failed]


def main():
    base.main()
    _, full = base.build_weight_tables()
    action = base.boundary_action(full)
    assert BUDGET >= max(base.FINE_BUDGET, base.COARSE_BUDGET)
    tables = []
    for q, depth, entries in LAYERS:
        table, gain = correction(q, depth, entries)
        action += gain
        tables.append(table)
    counts = []
    for i,(q,depth,_) in enumerate(LAYERS):
        start = 0
        if i+1 < len(LAYERS):
            next_q, next_depth, _ = LAYERS[i+1]
            assert next_q % q == 0 and Fraction(next_depth,next_q) < Fraction(depth,q)
            start = next_depth*q // next_q
        count = 0
        for first in range(start, depth):
            rows = representatives(q, first)
            count += len(rows)
            pending = []
            for lo in range(0,len(rows),180):
                selection = rows[lo:lo+180]
                labels = selection//q
                upper = full[GAPS,labels[:,FIRST],labels[:,SECOND]].copy()
                for j in range(i+1):
                    unit = LAYERS[j][0]
                    assert q % unit == 0
                    labels = selection//(q//unit)
                    upper += tables[j][GAPS,labels[:,FIRST],labels[:,SECOND]]
                remaining = verify_batch(upper)
                if len(remaining):
                    pending.append(remaining)
            if pending:
                base.check_family(np.zeros((N,N),dtype=np.int64), np.concatenate(pending),
                                  P, BUDGET, True)
        counts.append(count)
        print(f"Refinement q={q}, depth={depth}: {count} profiles", flush=True)
    assert tuple(counts) == EXPECTED_COUNTS
    assert action == EXPECTED_ACTION
    assert action/BUDGET == EXPECTED_RATIO
    assert EXPECTED_RATIO*base.PI_LO**2 > DECIMAL_LOWER
    print(f"Verified {EXPECTED_RATIO} * pi^2 = {float(EXPECTED_RATIO)*pi*pi:.12f}")


if __name__ == "__main__":
    main()

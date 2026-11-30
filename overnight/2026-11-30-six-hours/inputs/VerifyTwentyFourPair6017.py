#!/usr/bin/env python3
"""Exact arithmetic checks for the signed coarea certificate at 24 antipodal pairs."""

import os
from fractions import Fraction
from itertools import combinations, product
from math import ceil, factorial, pi

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import cho_solve, cholesky

N = 24
BLOCK = 12
WEIGHT_SCALE = 2048
ROTATION_SCALE = 32768
MODES = tuple(range(1, BLOCK, 2))
COARSE_BUDGET = Fraction(320423745, 32768)
FINE_BUDGET = Fraction(20029601, 2048)

# Cell entries (gap, first label, second label, numerator) use the least
# representative under exchange, complement, and signed rotation.
COARSE_CELLS = (
    (1, 0, 0, 4094016), (1, 0, 1, 2025004), (1, 1, 1, 987671),
    (1, 1, 2, 460739), (1, 2, 2, 73053), (1, 2, 3, 3293),
    (1, 3, 3, -108553), (1, 3, 4, -76434), (1, 4, 4, -59911),
    (1, 4, 5, -30050), (1, 5, 5, -19962), (1, 5, 6, -19768),
    (2, 0, 1, 267303), (2, 0, 2, 302893), (2, 1, 1, 907685),
    (2, 1, 2, 675897), (2, 1, 3, 298685), (2, 2, 2, 502708),
    (2, 2, 3, 241145), (2, 2, 4, 177046), (2, 3, 3, 33868),
    (2, 3, 4, -10519), (2, 3, 5, -16856), (2, 4, 4, -43417),
    (2, 4, 5, -48831), (2, 4, 6, -49047), (2, 5, 5, -51209),
    (2, 5, 6, -51387), (3, 0, 2, 124674), (3, 0, 3, 31699),
    (3, 1, 1, 248746), (3, 1, 2, 359492), (3, 1, 3, 314543),
    (3, 1, 4, 86508), (3, 2, 2, 507940), (3, 2, 3, 449096),
    (3, 2, 4, 280486), (3, 2, 5, 201886), (3, 3, 3, 407413),
    (3, 3, 4, 238624), (3, 3, 5, 148616), (3, 3, 6, 142145),
    (3, 4, 4, 111828), (3, 4, 5, 38983), (3, 4, 6, 24623),
    (3, 4, 7, 57720), (3, 5, 5, -191), (3, 5, 6, -1180),
    (4, 0, 3, 275031), (4, 0, 4, 139705), (4, 1, 2, 158184),
    (4, 1, 3, 304584), (4, 1, 4, 249149), (4, 1, 5, -5008),
    (4, 2, 2, 322296), (4, 2, 3, 396455), (4, 2, 4, 344601),
    (4, 2, 5, 138962), (4, 2, 6, 8054), (4, 3, 3, 463369),
    (4, 3, 4, 393282), (4, 3, 5, 195958), (4, 3, 6, 96169),
    (4, 3, 7, 100643), (4, 4, 4, 321822), (4, 4, 5, 152180),
    (4, 4, 6, 64132), (4, 4, 7, 65605), (4, 5, 5, 51843),
    (4, 5, 6, 38650), (5, 0, 4, 93750), (5, 0, 5, 9635),
    (5, 1, 3, 24925), (5, 1, 4, 168974), (5, 1, 5, 94501),
    (5, 1, 6, 7655), (5, 2, 2, -63073), (5, 2, 3, 99497),
    (5, 2, 4, 177415), (5, 2, 5, 104760), (5, 2, 6, 71578),
    (5, 2, 7, 93245), (5, 3, 3, 182685), (5, 3, 4, 251400),
    (5, 3, 5, 191088), (5, 3, 6, 170881), (5, 3, 7, 201263),
    (5, 3, 8, 79954), (5, 4, 4, 329004), (5, 4, 5, 271549),
    (5, 4, 6, 261441), (5, 4, 7, 301280), (5, 5, 5, 219987),
    (5, 5, 6, 218791), (6, 0, 5, 184515), (6, 1, 4, 36716),
    (6, 1, 5, 441423), (6, 2, 3, 40135), (6, 2, 4, 235200),
    (6, 2, 5, 590239), (6, 3, 3, 213446), (6, 3, 4, 380304),
    (6, 3, 5, 735078), (6, 4, 4, 558054), (6, 4, 5, 897614),
    (6, 5, 5, 1229911),
)
FINE_CELLS = (
    (1, 0, 0, 5871871), (1, 0, 1, 2450889), (1, 1, 1, 1244285),
    (1, 1, 2, 504920), (2, 0, 1, -2317625), (2, 0, 2, -983086),
    (2, 1, 1, -812575), (2, 1, 2, 17759), (2, 1, 3, -931179),
    (3, 0, 2, -148203), (3, 0, 3, 27696), (3, 1, 1, -321488),
    (3, 1, 2, -149555), (3, 1, 3, 94485), (3, 1, 4, 65363),
    (3, 2, 2, 2228), (4, 0, 3, 332303), (4, 0, 4, -50072),
    (4, 1, 2, 154599), (4, 1, 3, 417166), (4, 1, 4, 11349),
    (4, 1, 5, -161573), (4, 2, 2, -310170), (4, 2, 3, 688),
    (5, 0, 4, 138105), (5, 0, 5, 82073), (5, 1, 3, -23338),
    (5, 1, 4, -30532), (5, 1, 5, -92814), (5, 1, 6, -38792),
    (5, 2, 3, 5158), (6, 0, 5, 166487), (6, 0, 6, 153281),
    (6, 1, 4, 9872), (6, 1, 5, 210602), (6, 1, 6, 169383),
    (6, 1, 7, -6730), (6, 2, 3, -120864), (6, 2, 4, -102293),
    (7, 0, 6, 58531), (7, 0, 7, 64515), (7, 1, 5, 47291),
    (7, 1, 6, -19727), (7, 1, 7, -17233), (7, 1, 8, 4725),
    (7, 2, 4, 22992), (7, 2, 5, -173), (8, 0, 7, -84747),
    (8, 0, 8, -16601), (8, 1, 6, -171334), (8, 1, 7, -27038),
    (8, 1, 8, 31874), (8, 1, 9, -74261), (8, 2, 5, -25901),
    (9, 0, 8, -1470), (9, 0, 9, -9526), (9, 1, 7, 4759),
    (9, 1, 8, -26016), (9, 1, 9, -32470), (9, 1, 10, 8679),
    (10, 0, 9, 57202), (10, 0, 10, 78059), (10, 1, 8, -4260),
    (10, 1, 9, 100871), (10, 1, 10, 133150), (10, 1, 11, 33693),
    (10, 2, 7, 1349), (11, 0, 10, -16951), (11, 0, 11, -18006),
    (11, 1, 9, -915), (11, 1, 10, -29877), (11, 1, 11, -29877),
    (11, 1, 12, -15500), (12, 0, 11, 19114), (12, 1, 10, -26573),
    (12, 1, 11, 72187),
)
THIRD_BIN_SUPPORT = (
    (3, 2, 2), (4, 2, 2), (4, 2, 3), (5, 2, 3),
    (6, 2, 3), (6, 2, 4), (7, 2, 4), (7, 2, 5),
    (8, 2, 5), (9, 2, 6), (10, 2, 7), (11, 2, 8),
)

GAP = (17790, -26238, 592, 20197, 5478, -21236, -10411, 26668, 6492, -1527, 6437, -28875)
BOTH_INTERIOR = (1553, 1961, -169, -527, 1011, 1799)
ONE_OR_BOTH_INTERIOR = (-3936, -3936, 369, 1919, -1901, -3616)
FOURIER_ALLOCATIONS = (
    (20008, 0, 47214, 19261, 1920, 58838),
    (6301, 0, 8684, 3839, 33, 133),
    (-11228, 0, -20249, -8599, -252, -2794),
)


def orbit(size, gap, first, second):
    a, b = size - 1 - first, size - 1 - second
    return min((gap, first, second), (gap, second, first),
               (gap, a, b), (gap, b, a),
               (size - gap, second, a), (size - gap, a, second),
               (size - gap, b, first), (size - gap, first, b))


def cell_table(size, entries):
    values = {(d, a, b): w for d, a, b, w in entries}
    assert len(values) == len(entries)
    assert all(orbit(size, *k) == k for k in values)
    table = np.zeros((size, size, size), dtype=np.int64)
    for d, a, b in product(range(1, size), range(size), range(size)):
        table[d, a, b] = values.get(orbit(size, d, a, b), 0)
    return table


def build_weight_tables():
    coarse = cell_table(BLOCK, COARSE_CELLS)
    fine = cell_table(N, FINE_CELLS)
    support = set(THIRD_BIN_SUPPORT)
    for d, a, b, value in FINE_CELLS:
        depth = min(a, b, N - 1 - a, N - 1 - b)
        assert depth < 3
        if depth == 2:
            assert (d, a, b) in support
    coarse_total = coarse.copy()
    for d in range(1, BLOCK):
        coarse_total[d] += GAP[2 * min(d, BLOCK - d) - 1]
    full = fine.copy()
    for d, a, b in product(range(1, N), range(N), range(N)):
        ell = min(d, N - d)
        u, v = a // 2, b // 2
        if d % 2 == 0:
            full[d, a, b] += coarse_total[d // 2, u, v]
        else:
            first, second = int(2 <= u <= 9), int(2 <= v <= 9)
            full[d, a, b] += GAP[ell - 1]
            full[d, a, b] += BOTH_INTERIOR[ell // 2] * first * second
            full[d, a, b] += ONE_OR_BOTH_INTERIOR[ell // 2] * (first + second)
    return coarse_total, full


def boundary_action(full):
    result = 0
    for d, a, b in product(range(1, N), range(N), range(N)):
        corners = sum(abs(x - y) <= d and abs(x + y - N) <= N - d
                      for x in (a, a + 1) for y in (b, b + 1))
        result += (N - d) * max(0, corners - 2) * int(full[d, a, b])
    return Fraction(result, 2 * N * N * WEIGHT_SCALE)


def coarse_profiles():
    strings = np.arange(3**BLOCK)
    steps = np.stack([(strings // (3**j) % 3).astype(np.int8) - 1
                      for j in range(BLOCK)], axis=1)
    totals = steps.sum(axis=1)
    first = (BLOCK - 1 - totals) // 2
    rows = np.c_[first, first[:, None] + steps[:, :-1].cumsum(axis=1)]
    rows = rows[totals % 2 == 1]
    assert rows.shape == (265720, BLOCK)
    assert rows.min() == 0 and rows.max() == BLOCK - 1
    digits = BLOCK ** np.arange(BLOCK - 1, -1, -1)
    joined = np.c_[rows, BLOCK - 1 - rows]
    keys = rows @ digits
    keep = np.ones(len(keys), dtype=bool)
    for values in (joined, joined[:, ::-1]):
        for offset in range(2 * BLOCK):
            indices = (offset + np.arange(BLOCK)) % (2 * BLOCK)
            keep &= values[:, indices] @ digits >= keys
    result = rows[keep]
    assert len(result) == 5659
    return result


def rooted_profiles(first):
    deficit = 2 * first + 1
    rows = []
    for number_of_twos in range(deficit // 2 + 1):
        for twos in combinations(range(N), number_of_twos):
            allowed = [j for j in range(N) if j not in twos]
            for ones in combinations(allowed, deficit - 2 * number_of_twos):
                steps = np.ones(N, dtype=np.int8)
                steps[list(twos)] = -1
                steps[list(ones)] = 0
                rows.append(steps)
    steps = np.stack(rows)
    assert np.all(first + steps.sum(axis=1) == N - 1 - first)
    profiles = np.c_[np.full(len(steps), first),
                     first + steps[:, :-1].cumsum(axis=1)]
    assert np.all((0 <= profiles) & (profiles < N))
    return profiles


def fine_representative(row):
    row = tuple(row)
    extended = row + tuple(N - 1 - j for j in row)
    return min((v + v)[k:k + N] for v in (extended, extended[::-1])
               for k in range(2 * N))


def fine_profiles():
    outer = np.vstack((rooted_profiles(0), rooted_profiles(1)))
    checked = dict.fromkeys(fine_representative(row) for row in outer.tolist())
    assert len(checked) == 1134
    third = rooted_profiles(2)
    third = third[np.all((2 <= third) & (third < N - 2), axis=1)]
    occupied = set(THIRD_BIN_SUPPORT)
    lookup = np.zeros((N, N), dtype=bool)
    for d, label in product(range(1, N), range(2, N - 2)):
        lookup[d, label] = orbit(N, d, 2, label) in occupied
    matches = lookup[np.arange(1, N), third[:, 1:]].any(axis=1)
    for row in third[matches].tolist():
        checked.setdefault(fine_representative(row), None)
    assert len(checked) == 5746
    return np.asarray(list(checked), dtype=np.int64)


def skew_matrices(table, profiles):
    size = profiles.shape[1]
    i, j = np.triu_indices(size, 1)
    matrices = np.zeros((len(profiles), size, size), dtype=np.int64)
    matrices[:, i, j] = table[j - i, profiles[:, i], profiles[:, j]]
    matrices[:, j, i] = -matrices[:, i, j]
    return matrices


def arctan_bounds(denominator):
    upper = sum(Fraction((-1)**j, (2*j + 1)*denominator**(2*j + 1))
                for j in range(21))
    return upper - Fraction(1, 43*denominator**43), upper


PI_LO = Fraction(3141592653589793, 10**15)
PI_HI = Fraction(3141592653589794, 10**15)
lo5, hi5 = arctan_bounds(5)
lo239, hi239 = arctan_bounds(239)
assert PI_LO < 16 * lo5 - 4 * hi239 < 16 * hi5 - 4 * lo239 < PI_HI


def sin_bounds(numerator):
    x = numerator % (2 * N)
    if x > N:
        lo, hi = sin_bounds(x - N)
        return -hi, -lo
    if 2 * x > N:
        return sin_bounds(N - x)
    if x == 0:
        return Fraction(0), Fraction(0)
    if 2 * x == N:
        return Fraction(1), Fraction(1)
    a, b = PI_LO * x / N, PI_HI * x / N
    lo = sum((-1)**j * a**(2*j + 1) / factorial(2*j + 1) for j in range(8))
    hi = sum((-1)**j * b**(2*j + 1) / factorial(2*j + 1) for j in range(9))
    return lo, hi


def spectral_intervals(mode):
    result = []
    for sequence in (GAP[::2], BOTH_INTERIOR, ONE_OR_BOTH_INTERIOR):
        lower, upper = Fraction(0), Fraction(0)
        for d in range(1, N, 2):
            weight = Fraction(sequence[min(d, N - d) // 2], WEIGHT_SCALE)
            first, second = sin_bounds(d * mode)
            lower += min(weight * first, weight * second)
            upper += max(weight * first, weight * second)
        result.append((lower, upper))
    return result


def rotation_allowances(profiles):
    allocations = np.asarray(FOURIER_ALLOCATIONS, dtype=np.int64).copy()
    for j, k in enumerate(MODES):
        diag1, diag2, offdiag = (int(x) for x in allocations[:, j])
        intervals = spectral_intervals(k)
        increment = 0
        while True:
            checks = []
            for sign in (-1, 1):
                a = Fraction(diag1 + increment, WEIGHT_SCALE)
                b = Fraction(diag2 + increment, WEIGHT_SCALE)
                a -= max(sign * x for x in intervals[0])
                b -= max(sign * x for x in intervals[1])
                c = max(abs(Fraction(offdiag, WEIGHT_SCALE) - sign * x)
                        for x in intervals[2])
                checks.append(min(a, b) >= 0 and a*b >= c*c)
            if all(checks):
                break
            increment = 1 if increment == 0 else 2 * increment
            assert increment <= 2**25
        allocations[:2, j] += increment

    rows = np.zeros((3, BLOCK), dtype=np.int64)
    for i, d in product(range(3), range(BLOCK)):
        low, high = Fraction(0), Fraction(0)
        for j, k in enumerate(MODES):
            a, b = sin_bounds(12 + 2*k*d)
            weight = Fraction(2*int(allocations[i, j]), BLOCK * WEIGHT_SCALE)
            low += min(a*weight, b*weight)
            high += max(a*weight, b*weight)
        value = round((low + high) * Fraction(ROTATION_SCALE, 2))
        assert max(abs(x - Fraction(value, ROTATION_SCALE)) for x in (low, high)) \
            <= Fraction(1, ROTATION_SCALE)
        rows[i, d] = value
    lag = np.abs(np.arange(BLOCK)[:, None] - np.arange(BLOCK))
    a, b, c = rows[:, lag]
    gate = ((2 <= profiles) & (profiles <= 9)).astype(np.int64)
    left, right = gate[:, :, None], gate[:, None, :]
    return (a + b * (left * right) + c * (left + right)
            + (4 * BLOCK) * np.eye(BLOCK, dtype=np.int64))


def exact_gram(real, imaginary, diagonal, padding):
    # This is the realification of diag(diagonal) - (real + i*imaginary).
    size = len(diagonal)
    k = np.empty((2*size, 2*size), dtype=np.int64)
    r = np.diag(diagonal) - real
    k[:size, :size] = k[size:, size:] = r
    k[:size, size:] = imaginary
    k[size:, :size] = -imaginary
    factor_scale = 26000 if size == BLOCK else 40000
    factor = np.rint(np.linalg.cholesky(k - padding * np.eye(2*size))
                     * factor_scale).astype(np.int64)
    largest = int(np.max(np.abs(factor)))
    assert 2*size*largest**2 < 2**62
    row_squares = int(np.max((factor*factor).sum(axis=1)))
    bound = row_squares + factor_scale**2 * int(np.max(np.abs(k)))
    assert 2*size*bound < 2**62
    remainder = factor_scale**2 * k - factor @ factor.T
    return np.all(2*np.diag(remainder) >= np.abs(remainder).sum(axis=1))


def seeds(count, size, random, rng):
    rank = 3
    if random:
        z = rng.normal(size=(count, size, rank))
        z = z + 1j*rng.normal(size=(count, size, rank))
        return z / np.linalg.norm(z, axis=2, keepdims=True)
    angles = pi*np.arange(size)[:, None] * (1 + 2*np.arange(rank)[None, :])/size
    return np.broadcast_to(np.exp(1j*angles)/np.sqrt(rank),
                           (count, size, rank)).copy()


def phase_iteration(matrices, z, sweeps):
    size = matrices.shape[1]
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    for step in range(sweeps):
        order = range(size) if step % 2 == 0 else reversed(range(size))
        for i in order:
            v = np.einsum("bj,bjr->br", matrices[:, i, :], z)
            v -= diagonal[:, i, None] * z[:, i, :]
            norms = np.linalg.norm(v, axis=1)
            z[:, i, :] = np.where(norms[:, None] > 1e-12,
                                   v/np.maximum(norms[:, None], 1e-12), z[:, i, :])
    return z


def tighten_diagonal(A,init,sm=.0018):
    dim=len(A);ii=np.arange(dim)
    Off=-A.copy()
    on=A.diagonal().real
    d=init.copy()
    Off[ii,ii]=d-on
    d+=max(0,1.-np.linalg.eigvalsh(Off)[0])
    for mu in (25.,5.,1.,.2,.04,.008,sm):
        for k in range(20):
            Off[ii,ii]=d-on
            L=cholesky(Off,lower=True,check_finite=False)
            Z=cho_solve((L,True),np.eye(dim),check_finite=False)
            gr=1-mu*Z.diagonal().real
            step=-np.linalg.solve(mu*(np.abs(Z)**2),gr)
            sl=gr@step
            if -sl<max(3e-9,mu*2e-6):break
            f=d.sum()-2*mu*np.log(L.diagonal().real).sum()
            a=1.
            for b in range(40):
                alt=d+a*step
                Off[ii,ii]=alt-on
                try:
                    L2=cholesky(Off,lower=True,check_finite=False)
                except np.linalg.LinAlgError:
                    a*=.5
                    continue
                f2=alt.sum()-2*mu*np.log(L2.diagonal().real).sum()
                if f2<=f+.025*a*sl:
                    d=alt
                    break
                a*=.5
            else:break
    return d


def check_family(real, imaginary, scale, budget, half_trace, *, verbose=True):
    rng = np.random.default_rng(742616)
    count, size, _ = imaginary.shape
    coord = np.arange(size)
    trace_limit = int(budget*scale*(2 if half_trace else 1))
    assert Fraction(trace_limit, scale*(2 if half_trace else 1)) == budget
    current = np.full(count, 10**12, dtype=np.int64)
    diagonals = np.zeros((count, size), dtype=np.int64)
    for sweep in range(3):
        pending = np.flatnonzero(current > trace_limit)
        if not len(pending):
            break
        for start in range(0, len(pending), 240):
            i = pending[start:start + 240]
            a = real[i] if real.ndim == 3 else real
            matrices = a + 1j*imaginary[i]
            z = seeds(len(i), size, sweep > 0, rng)
            z = phase_iteration(matrices/scale, z, 235 if sweep == 0 else 380)
            d = np.ceil(np.real((np.conj(z)*(matrices @ z)).sum(axis=2)))
            d = np.maximum(d, 0).astype(np.int64)
            test = -matrices
            test[:, coord, coord] += d
            shift = np.maximum(0, np.ceil(.6 - np.linalg.eigvalsh(test)[:, 0]))
            for row, j in enumerate(i):
                base = d[row] + int(shift[row])
                a = real[j] if real.ndim == 3 else real
                for extra in (0, 1, 3, 7, 15, 31, 63, 127, 255):
                    proposal = base + extra
                    if int(proposal.sum()) >= current[j]:
                        break
                    if exact_gram(a, imaginary[j], proposal, .3 + extra/2):
                        current[j] = int(proposal.sum())
                        diagonals[j] = proposal
                        break

    for j in np.flatnonzero(current > trace_limit):
        a = real[j] if real.ndim == 3 else real
        matrix = a + 1j*imaginary[j]
        initial = diagonals[j]/scale
        if current[j] == 10**12:
            initial = (np.abs(a) + np.abs(imaginary[j])).sum(axis=1)/scale
        for accuracy in (.0018, .00036, .00008):
            guess = tighten_diagonal(matrix/scale, initial, accuracy)
            d = np.ceil(guess * scale).astype(np.int64)
            test = -matrix
            test[coord, coord] += d
            d += max(0, ceil(.6 - np.linalg.eigvalsh(test)[0]))
            for extra in (0, 1, 2, 4, 8, 16, 32, 64, 128):
                proposal = d + extra
                if proposal.sum() > trace_limit:
                    break
                if exact_gram(a, imaginary[j], proposal, .3 + extra/2):
                    current[j] = int(proposal.sum())
                    diagonals[j] = proposal
                    break
            if current[j] <= trace_limit:
                break
    assert np.all(current <= trace_limit), (int(current.max()), trace_limit)
    if verbose:
        print(f"Checked {count} profiles with budget {budget}")
    return diagonals


def main(lean_witness=False):
    coarse_table, full_table = build_weight_tables()
    action = boundary_action(full_table)
    assert action == Fraction(97699335, 16384)

    coarse = coarse_profiles()
    coarse_real = rotation_allowances(coarse)
    assert ROTATION_SCALE % WEIGHT_SCALE == 0
    coarse_imaginary = -skew_matrices(coarse_table, coarse)
    coarse_imaginary *= ROTATION_SCALE // WEIGHT_SCALE
    coarse_diagonal = check_family(coarse_real, coarse_imaginary, ROTATION_SCALE,
                                   COARSE_BUDGET, False, verbose=not lean_witness)

    fine = fine_profiles()
    fine_real = np.zeros((N, N), dtype=np.int64)
    fine_imaginary = -skew_matrices(full_table, fine)
    fine_diagonal = check_family(fine_real, fine_imaginary, WEIGHT_SCALE,
                                 FINE_BUDGET, True, verbose=not lean_witness)

    ratio = action / max(COARSE_BUDGET, FINE_BUDGET)
    assert ratio == Fraction(97699335, 160236808)
    assert Fraction(60176797000, 10**10) < ratio*PI_LO**2
    assert ratio*PI_HI**2 < Fraction(60176797001, 10**10)
    if lean_witness:
        for profiles, diagonal in ((coarse, coarse_diagonal), (fine, fine_diagonal)):
            for p, d in sorted(zip(profiles.tolist(), diagonal.tolist())):
                print(" ".join(map(str, [len(p), *p, *d])))
    else:
        print(f"Area bound {ratio} * pi^2 = {float(ratio)*pi*pi:.12f}...")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean-witness", action="store_true",
                        help="stream profiles and integer diagonals for the Lean checker")
    main(parser.parse_args().lean_witness)

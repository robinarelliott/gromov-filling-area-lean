"""Search for violated 24-pair pointwise SDP constraints in the coarse core.

The input is a signed integer numerator table of shape (24, 12, 12), in the
weight units of VerifyTwentyFourPairTwoGrid.P. A reported value is a rigorous
lower bound on the required dual budget for that profile. This search does
not certify an area bound or certify that all profiles pass.
"""
import argparse
from fractions import Fraction

import numpy as np

import VerifyTwentyFourPairWide as wide

base = wide.base
P = wide.P
SIZE = 12
FIRST, SECOND = np.triu_indices(SIZE, 1)


def odd_profiles(depth):
    # The coarse 12-profile satisfies successive differences in {-1,0,1}
    # and its thirteenth label equals 11 minus the first label.
    words = np.arange(3**SIZE)
    steps = np.stack([words // 3**j % 3 - 1 for j in range(SIZE)], axis=1)
    sums = steps.sum(axis=1)
    initial = (11 - sums) // 2
    rows = np.c_[initial, initial[:, None] + steps[:, :-1].cumsum(axis=1)]
    return rows[(sums % 2 == 1) & ((depth <= rows) & (rows < 12-depth)).all(axis=1)].astype(np.int8)


def fine_feasible(rows):
    # Propagate the possible fine-label interval for each initial fine label.
    accepted = np.zeros(len(rows), dtype=bool)
    for bit in (0, 1):
        initial = 2*rows[:, 0] + bit
        low = high = initial
        valid = np.ones(len(rows), dtype=bool)
        for column in rows[:, 1:].T:
            low = np.maximum(low - 1, 2*column)
            high = np.minimum(high + 1, 2*column + 1)
            valid &= low <= high
        accepted |= valid & (low - 1 <= 23 - initial) & (23 - initial <= high + 1)
    return accepted


def fixed_mode_scores(table, rows, mode):
    # On a parity block, neighboring indices are separated by two 24-grid steps.
    score = np.zeros(len(rows))
    for i, j in zip(FIRST, SECOND):
        angle = mode*np.pi*(j-i)/SIZE
        score += np.sin(angle) * table[2*(j-i), rows[:, i], rows[:, j]] / P
    return score


def promising_interleavings(table, even, odd, odd_scores, depth, count):
    nxt = np.r_[even[1:], 11-even[0]]
    low = np.maximum(even, nxt) - 1
    high = np.minimum(even, nxt) + 1
    ok = np.ones(len(odd), dtype=bool)
    for j in range(SIZE):
        ok &= (low[j] <= odd[:, j]) & (odd[:, j] <= high[j])
    ids = np.flatnonzero(ok)
    choices = odd[ids]
    if not len(choices):
        return np.empty((0, 24), dtype=np.int8), 0

    i, j = np.indices((SIZE, SIZE))
    gap = 2*j + 1 - 2*i
    cross = np.zeros((SIZE, SIZE, SIZE))
    for label in range(depth, SIZE-depth):
        cross[:, :, label] = np.where(gap > 0,
            table[gap, even[i], label], -table[-gap, label, even[i]]) / P
    scores = np.full(len(choices), -np.inf)
    for k in (1, 3):
        fixed = fixed_mode_scores(table, even[None], k)[0]
        for ell in (1, 3):
            for sign in (-1, 1):
                # The free relative phase gives the absolute value of the
                # complex cross term while preserving both diagonal blocks.
                phase = np.exp(1j*np.pi*(sign*ell*j-k*i)/SIZE)
                partial = (cross * phase[:, :, None]).sum(axis=0)
                mixed = np.abs(partial[np.arange(SIZE), choices].sum(axis=1))
                scores = np.maximum(scores, fixed + sign*odd_scores[ell][ids] + mixed)
    chosen = np.argsort(scores)[-count:]
    rows = np.empty((len(chosen), 2*SIZE), dtype=np.int8)
    rows[:, ::2], rows[:, 1::2] = even, choices[chosen]
    return rows[fine_feasible(rows)], len(choices)


def witness(table, row, z):
    # Truncation provides rational Gram rows in the unit ball. Complete
    # their norms in mutually orthogonal new directions if unit rows are
    # required. These directions contribute zero to every off-diagonal term.
    q = 10**5
    real = np.trunc(q*z.real).astype(np.int64)
    imag = np.trunc(q*z.imag).astype(np.int64)
    assert np.all((real**2 + imag**2).sum(axis=1) <= q*q)
    total = 0
    for i, j in zip(*np.triu_indices(len(row), 1)):
        area = int(real[i] @ imag[j] - imag[i] @ real[j])
        total += int(table[j-i, row[i], row[j]]) * area
    return Fraction(total, P*q*q)


def search(table, depth, samples, top, seed):
    even = base.coarse_profiles()
    even = even[((depth <= even) & (even < SIZE-depth)).all(axis=1)]
    even = even[np.random.default_rng(seed).permutation(len(even))[:samples]]
    odd = odd_profiles(depth)
    odd_scores = {k: fixed_mode_scores(table, odd, k) for k in (1, 3)}
    trial_rows = []
    screened = 0
    for row in even:
        chosen, count = promising_interleavings(table, row, odd, odd_scores, depth, top)
        trial_rows.extend(chosen)
        screened += count
    if not trial_rows:
        raise ValueError("No feasible trial rows")
    best, best_row = None, None
    for first in range(0, len(trial_rows), 180):
        rows = np.asarray(trial_rows[first:first+180])
        matrix = -1j * base.skew_matrices(table, rows) / P
        z = base.phase_iteration(matrix, base.seeds(len(rows), 24, False, None), 120)
        scores = .5 * (z.conj() * (matrix @ z)).sum(axis=(1, 2)).real
        for which in np.argsort(scores)[-3:]:
            value = witness(table, rows[which], z[which])
            if best is None or value > best:
                best, best_row = value, rows[which].tolist()
    print(f"{screened} interleavings screened, {len(trial_rows)} feasible trial rows")
    print(f"Required budget >= {best} = {float(best):.8f}")
    print(f"Profile {best_row}")
    return best, best_row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", help="24 x 12 x 12 .npy integer numerator table")
    parser.add_argument("--depth", type=int, default=3, choices=(2,3,4,5))
    parser.add_argument("--samples", type=int, default=350)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--seed", type=int, default=1782)
    args = parser.parse_args()
    if args.samples < 1 or args.top < 1:
        parser.error("--samples and --top must be positive")
    table = np.load(args.table, allow_pickle=False) if args.table else wide.weight_tables()[1]
    if table.shape != (24,12,12) or table.dtype.kind != "i":
        parser.error("Expected a signed integer numerator table of shape (24,12,12)")
    search(table, args.depth, args.samples, args.top, args.seed)


if __name__ == "__main__":
    main()
